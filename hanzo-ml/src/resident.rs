//! The one registry of weights already resident on a device, shared across co-loaded models.
//!
//! A weight is named by its identity: `File` (inode, offset, length) or `Named` (inode plus
//! tensor name) is the fast path and needs no hashing; `Content` (blake3 of the bytes) finds
//! the same bytes in a different file. Entries are weak, so a weight no model holds is freed
//! and its entry pruned. Quantized GGUF tensors and dense safetensors tensors both go
//! through [`Registry::share`].

use crate::{Result, Tensor, WeakTensor};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, LazyLock, Mutex};

/// A file as it is now: inode, size and modification time. Replacing a checkpoint, even in
/// place, changes at least one of them, so a stale tensor is never matched to new bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FileId {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: u128,
}

/// Where a weight's bytes come from.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Identity {
    /// A byte range of a file.
    File { file: FileId, offset: u64, len: u64 },
    /// A named tensor of a file.
    Named { file: FileId, name: String },
    /// blake3 of the tensor's bytes.
    Content([u8; 32]),
}

/// What must also match for two weights to be interchangeable.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Meta {
    dtype: String,
    dims: Vec<usize>,
    device: String,
}

impl Meta {
    pub fn new(dtype: impl std::fmt::Debug, dims: &[usize], device: &crate::Device) -> Self {
        Self {
            dtype: format!("{dtype:?}"),
            dims: dims.to_vec(),
            device: format!("{:?}", device.location()),
        }
    }
}

/// A resident handle that can be held weakly.
pub trait Strong: Clone {
    type Weak;
    fn downgrade(&self) -> Self::Weak;
    fn upgrade(weak: &Self::Weak) -> Option<Self>;
    fn is_alive(weak: &Self::Weak) -> bool;
}

impl Strong for Tensor {
    type Weak = WeakTensor;
    fn downgrade(&self) -> WeakTensor {
        Tensor::downgrade(self)
    }
    fn upgrade(weak: &WeakTensor) -> Option<Self> {
        weak.upgrade()
    }
    fn is_alive(weak: &WeakTensor) -> bool {
        weak.is_alive()
    }
}

impl Strong for Arc<crate::quantized::QStorage> {
    type Weak = std::sync::Weak<crate::quantized::QStorage>;
    fn downgrade(&self) -> Self::Weak {
        Arc::downgrade(self)
    }
    fn upgrade(weak: &Self::Weak) -> Option<Self> {
        weak.upgrade()
    }
    fn is_alive(weak: &Self::Weak) -> bool {
        weak.strong_count() > 0
    }
}

type Map<S> = HashMap<(Identity, Meta), <S as Strong>::Weak>;

pub struct Registry<S: Strong> {
    map: Mutex<Map<S>>,
    /// Keys being loaded right now: a second loader of the same key waits for the first.
    loading: Mutex<HashSet<(Identity, Meta)>>,
    done: Condvar,
}

impl<S: Strong> Default for Registry<S> {
    fn default() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            loading: Mutex::new(HashSet::new()),
            done: Condvar::new(),
        }
    }
}

/// Holds a key's load; dropping it (also on error or panic) wakes the waiters.
struct Flight<'a, S: Strong> {
    registry: &'a Registry<S>,
    key: (Identity, Meta),
}

impl<S: Strong> Drop for Flight<'_, S> {
    fn drop(&mut self) {
        if let Ok(mut loading) = self.registry.loading.lock() {
            loading.remove(&self.key);
        }
        self.registry.done.notify_all();
    }
}

impl<S: Strong> Registry<S> {
    /// Number of live registry keys: a weight registered under a file and a content identity
    /// holds two.
    pub fn len(&self) -> usize {
        self.map
            .lock()
            .map(|m| m.values().filter(|w| S::is_alive(w)).count())
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Map<S>>> {
        self.map
            .lock()
            .map_err(|e| crate::Error::Msg(format!("resident registry poisoned: {e}")))
    }

    /// Take the load of `key`, waiting while another thread holds it.
    fn begin(&self, id: &Identity, meta: &Meta) -> Result<Flight<'_, S>> {
        let key = (id.clone(), meta.clone());
        let mut loading = self
            .loading
            .lock()
            .map_err(|e| crate::Error::Msg(format!("resident registry poisoned: {e}")))?;
        while loading.contains(&key) {
            loading = self
                .done
                .wait(loading)
                .map_err(|e| crate::Error::Msg(format!("resident registry poisoned: {e}")))?;
        }
        loading.insert(key.clone());
        Ok(Flight {
            registry: self,
            key,
        })
    }

    /// Entries in the map, live or not (dead ones are pruned on the next insert or via [`Self::prune`]).
    pub fn entries(&self) -> usize {
        self.map.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Explicitly remove expired weak entries and return the number of remaining entries.
    pub fn prune(&self) -> usize {
        self.map
            .lock()
            .map(|mut m| {
                m.retain(|_, w| S::is_alive(w));
                m.len()
            })
            .unwrap_or(0)
    }

    /// GPU-only sharing guard: bypasses the registry when `device.is_cpu()` so transient CPU
    /// staging allocations never enter or pollute the resident cache.
    pub fn share_non_cpu(
        &self,
        device: &crate::Device,
        fast: Option<Identity>,
        meta: Meta,
        slow: impl FnOnce() -> Result<Option<Identity>>,
        load: impl FnOnce() -> Result<S>,
    ) -> Result<S> {
        if device.is_cpu() {
            return load();
        }
        self.share(fast, meta, slow, load)
    }

    fn find(&self, id: &Identity, meta: &Meta) -> Result<Option<S>> {
        Ok(self
            .lock()?
            .get(&(id.clone(), meta.clone()))
            .and_then(S::upgrade))
    }

    /// The weight named by `fast`, else by `slow()`, else `load()`ed and registered under both.
    /// `slow` runs only after `fast` misses; it returns `None` when there is no content
    /// identity to try (e.g. the weight is on the CPU, where hashing would fault the file in).
    ///
    /// Loading is single-flight per identity: threads asking for the same weight at once load
    /// it once, and the others take the result.
    pub fn share(
        &self,
        fast: Option<Identity>,
        meta: Meta,
        slow: impl FnOnce() -> Result<Option<Identity>>,
        load: impl FnOnce() -> Result<S>,
    ) -> Result<S> {
        let _fast_flight = match &fast {
            Some(f) => Some(self.begin(f, &meta)?),
            None => None,
        };
        if let Some(f) = &fast {
            if let Some(s) = self.find(f, &meta)? {
                return Ok(s);
            }
        }
        let slow = slow()?;
        let _slow_flight = match &slow {
            Some(c) => Some(self.begin(c, &meta)?),
            None => None,
        };
        if let Some(c) = &slow {
            if let Some(s) = self.find(c, &meta)? {
                if let Some(f) = fast {
                    self.lock()?.insert((f, meta), s.downgrade());
                }
                return Ok(s);
            }
        }
        // Load outside the map lock: a device upload must not serialise unrelated loads.
        let loaded = load()?;
        let mut map = self.lock()?;
        map.retain(|_, w| S::is_alive(w));
        for id in fast.into_iter().chain(slow) {
            map.insert((id, meta.clone()), loaded.downgrade());
        }
        Ok(loaded)
    }
}

static DENSE: LazyLock<Registry<Tensor>> = LazyLock::new(Registry::default);
static QUANTIZED: LazyLock<Registry<Arc<crate::quantized::QStorage>>> =
    LazyLock::new(Registry::default);

/// Registry of dense tensors (safetensors).
pub fn dense() -> &'static Registry<Tensor> {
    &DENSE
}

/// Registry of quantized GGUF storage.
pub fn quantized() -> &'static Registry<Arc<crate::quantized::QStorage>> {
    &QUANTIZED
}

/// The identity of an open file; `None` where the platform has no inode.
#[cfg(unix)]
pub fn file_id(file: &std::fs::File) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata().ok()?;
    let mtime_ns = u128::try_from(m.mtime()).ok()? * 1_000_000_000 + m.mtime_nsec() as u128;
    Some(FileId {
        dev: m.dev(),
        ino: m.ino(),
        size: m.len(),
        mtime_ns,
    })
}

#[cfg(not(unix))]
pub fn file_id(_: &std::fs::File) -> Option<FileId> {
    None
}

/// The identity of the file at `path`.
pub fn path_id(path: &std::path::Path) -> Option<FileId> {
    file_id(&std::fs::File::open(path).ok()?)
}

/// The content identity of `bytes`.
pub fn content(bytes: &[u8]) -> Identity {
    Identity::Content(*blake3::hash(bytes).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Device};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    fn fid(ino: u64) -> FileId {
        FileId {
            dev: 1,
            ino,
            size: 1024,
            mtime_ns: 42,
        }
    }

    #[test]
    fn cpu_staging_is_never_retained() -> Result<()> {
        let reg: Registry<Tensor> = Registry::default();
        let cpu = Device::Cpu;
        let loads = AtomicUsize::new(0);
        let fast = Some(Identity::Named {
            file: fid(1),
            name: "w".into(),
        });
        let meta = Meta::new(DType::F32, &[2, 2], &cpu);

        let t1 = reg.share_non_cpu(
            &cpu,
            fast.clone(),
            meta.clone(),
            || Ok(Some(content(b"staging"))),
            || {
                loads.fetch_add(1, Ordering::SeqCst);
                Tensor::ones((2, 2), DType::F32, &cpu)
            },
        )?;
        let t2 = reg.share_non_cpu(
            &cpu,
            fast,
            meta,
            || Ok(Some(content(b"staging"))),
            || {
                loads.fetch_add(1, Ordering::SeqCst);
                Tensor::ones((2, 2), DType::F32, &cpu)
            },
        )?;

        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert!(!t1.shares_storage(&t2));
        assert_eq!(reg.len(), 0);
        assert_eq!(reg.entries(), 0);
        Ok(())
    }

    #[test]
    fn single_flight_leader_error_wakes_waiters_and_recovers() -> Result<()> {
        let reg = Arc::new(Registry::<Tensor>::default());
        let attempts = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(2));
        let key_id = Identity::Named {
            file: fid(77),
            name: "w".into(),
        };
        let meta = Meta::new(DType::F32, &[2], &Device::Cpu);

        let spawn_worker = |reg: Arc<Registry<Tensor>>,
                            attempts: Arc<AtomicUsize>,
                            barrier: Arc<Barrier>,
                            key_id: Identity,
                            meta: Meta| {
            std::thread::spawn(move || {
                barrier.wait();
                reg.share(
                    Some(key_id),
                    meta,
                    || Ok(None),
                    || {
                        let n = attempts.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        if n == 0 {
                            Err(crate::Error::Msg("transient load error".into()))
                        } else {
                            Tensor::new(&[9f32, 10.], &Device::Cpu)
                        }
                    },
                )
            })
        };

        let h1 = spawn_worker(
            Arc::clone(&reg),
            Arc::clone(&attempts),
            Arc::clone(&barrier),
            key_id.clone(),
            meta.clone(),
        );
        let h2 = spawn_worker(
            Arc::clone(&reg),
            Arc::clone(&attempts),
            barrier,
            key_id,
            meta,
        );

        let r1 = h1.join().expect("worker 1 panicked");
        let r2 = h2.join().expect("worker 2 panicked");
        assert!(r1.is_ok() ^ r2.is_ok());
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        drop((r1, r2));
        assert_eq!(reg.prune(), 0);
        Ok(())
    }

    #[test]
    fn explicit_prune_and_weak_storage_release() -> Result<()> {
        let reg: Registry<Tensor> = Registry::default();
        let cpu = Device::Cpu;
        let t1 = reg.share(
            Some(Identity::Named {
                file: fid(10),
                name: "w".into(),
            }),
            Meta::new(DType::F32, &[4], &cpu),
            || Ok(Some(content(b"payload"))),
            || Tensor::new(&[1f32, 2., 3., 4.], &cpu),
        )?;
        let t2 = reg.share(
            Some(Identity::Named {
                file: fid(10),
                name: "w".into(),
            }),
            Meta::new(DType::F32, &[4], &cpu),
            || Ok(None),
            || Err(crate::Error::Msg("must not reload".into())),
        )?;
        assert!(t1.shares_storage(&t2));
        let weak = t1.downgrade();
        assert!(weak.is_alive());
        assert_eq!(reg.len(), 2);
        assert_eq!(reg.entries(), 2);

        // A reshaped view shares underlying storage, while a full copy gets distinct storage.
        let view = t1.reshape((2, 2))?;
        assert!(t1.shares_storage(&view));
        let copy = t1.copy()?;
        assert!(!t1.shares_storage(&copy));
        drop((t1, t2));
        // View is a distinct Tensor_ holding the same Arc<RwLock<Storage>>; WeakTensor tracks the
        // registered Tensor_ handle so the registry entry expires once direct owners drop.
        assert!(!weak.is_alive());
        assert!(weak.upgrade().is_none());
        assert_eq!(reg.len(), 0);
        assert_eq!(reg.prune(), 0);
        assert_eq!(reg.entries(), 0);
        drop((view, copy));
        Ok(())
    }

    #[test]
    fn meta_distinguishes_shape_dtype_and_device() -> Result<()> {
        let reg: Registry<Tensor> = Registry::default();
        let cpu = Device::Cpu;
        let id = content(b"same-bytes");

        let mk_meta = |dtype: DType, dims: &[usize], dev_label: &str| Meta {
            dtype: format!("{dtype:?}"),
            dims: dims.to_vec(),
            device: dev_label.to_string(),
        };

        let a = reg.share(
            None,
            mk_meta(DType::F32, &[2, 2], "Cuda(0)"),
            || Ok(Some(id.clone())),
            || Tensor::ones((2, 2), DType::F32, &cpu),
        )?;
        let diff_shape = reg.share(
            None,
            mk_meta(DType::F32, &[4], "Cuda(0)"),
            || Ok(Some(id.clone())),
            || Tensor::ones(4, DType::F32, &cpu),
        )?;
        let diff_dtype = reg.share(
            None,
            mk_meta(DType::F16, &[2, 2], "Cuda(0)"),
            || Ok(Some(id.clone())),
            || Tensor::ones((2, 2), DType::F16, &cpu),
        )?;
        let diff_dev = reg.share(
            None,
            mk_meta(DType::F32, &[2, 2], "Cuda(1)"),
            || Ok(Some(id)),
            || Tensor::ones((2, 2), DType::F32, &cpu),
        )?;

        assert!(!a.shares_storage(&diff_shape));
        assert!(!a.shares_storage(&diff_dtype));
        assert!(!a.shares_storage(&diff_dev));
        assert_eq!(reg.len(), 4);
        drop((a, diff_shape, diff_dtype, diff_dev));
        assert_eq!(reg.prune(), 0);
        Ok(())
    }
}
