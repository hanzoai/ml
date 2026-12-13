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

    #[cfg(test)]
    fn with_device_label(dtype: impl std::fmt::Debug, dims: &[usize], device: &str) -> Self {
        Self {
            dtype: format!("{dtype:?}"),
            dims: dims.to_vec(),
            device: device.to_string(),
        }
    }
}

/// A resident handle that can be held weakly.
pub trait Strong: Clone {
    type Weak;
    fn downgrade(&self) -> Self::Weak;
    fn upgrade(weak: &Self::Weak) -> Option<Self>;
    fn is_alive(weak: &Self::Weak) -> bool;
    /// Returns `true` when this value is safe to retain in the shared registry.
    fn is_shareable(&self) -> bool {
        true
    }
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
    /// Mutable `Var` tensors (`is_variable() == true`) must never enter the shared registry
    /// because `Tensor` storage is interior-mutable without automatic copy-on-write.
    fn is_shareable(&self) -> bool {
        !self.is_variable()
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

    fn find(&self, id: &Identity, meta: &Meta) -> Result<Option<S>> {
        Ok(self
            .lock()?
            .get(&(id.clone(), meta.clone()))
            .and_then(S::upgrade))
    }

    /// [`Self::share`] for weights that live on an accelerator. A CPU load bypasses the
    /// registry: the CPU tensors are transient staging that must never enter or outlive a load.
    pub fn share_gpu(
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
            Some(c) if fast.as_ref() != Some(c) => Some(self.begin(c, &meta)?),
            _ => None,
        };
        if let Some(c) = &slow {
            if fast.as_ref() != Some(c) {
                if let Some(s) = self.find(c, &meta)? {
                    if let Some(f) = fast {
                        self.lock()?.insert((f, meta), s.downgrade());
                    }
                    return Ok(s);
                }
            }
        }
        // Load outside the map lock: a device upload must not serialise unrelated loads.
        let loaded = load()?;
        if loaded.is_shareable() {
            let mut map = self.lock()?;
            map.retain(|_, w| S::is_alive(w));
            for id in fast.into_iter().chain(slow) {
                map.insert((id, meta.clone()), loaded.downgrade());
            }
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
    use crate::{DType, Device, Error, Var};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, Weak};

    #[cfg(unix)]
    struct TestDir(std::path::PathBuf);

    #[cfg(unix)]
    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "hanzo-ml-resident-{label}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    #[cfg(unix)]
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn meta_separates_device_labels() -> Result<()> {
        let reg: Registry<Tensor> = Registry::default();
        let cpu = Device::Cpu;
        let digest = content(b"same-payload-two-devices");

        let dev0 = reg.share(
            Some(digest.clone()),
            Meta::with_device_label(DType::F32, &[2, 2], "Cuda(0)"),
            || Ok(None),
            || Tensor::ones((2, 2), DType::F32, &cpu),
        )?;
        let dev1 = reg.share(
            Some(digest),
            Meta::with_device_label(DType::F32, &[2, 2], "Cuda(1)"),
            || Ok(None),
            || Tensor::ones((2, 2), DType::F32, &cpu),
        )?;
        assert!(!dev0.shares_storage(&dev1));
        assert_eq!(reg.len(), 2);
        drop((dev0, dev1));
        assert_eq!(reg.prune(), 0);
        assert_eq!(reg.entries(), 0);
        Ok(())
    }

    #[test]
    fn single_flight_leader_panic_wakes_waiters_and_recovers() -> Result<()> {
        let reg = Arc::new(Registry::<Tensor>::default());
        let id = content(b"single-flight-panic-recover");
        let meta = Meta::with_device_label(DType::F32, &[2], "Cuda(0)");
        let leader_started = Arc::new(Barrier::new(2));

        let reg_l = Arc::clone(&reg);
        let id_l = id.clone();
        let meta_l = meta.clone();
        let started_l = Arc::clone(&leader_started);
        let leader = std::thread::spawn(move || {
            let _ = reg_l.share(
                Some(id_l),
                meta_l,
                || Ok(None),
                || {
                    started_l.wait();
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    panic!("simulated loader panic");
                },
            );
        });

        let reg_w = Arc::clone(&reg);
        let id_w = id;
        let meta_w = meta;
        let started_w = Arc::clone(&leader_started);
        let waiter = std::thread::spawn(move || {
            started_w.wait();
            reg_w.share(
                Some(id_w),
                meta_w,
                || Ok(None),
                || Tensor::new(&[3f32, 4.], &Device::Cpu),
            )
        });

        assert!(leader.join().is_err());
        let recovered = waiter.join().expect("waiter must not panic")?;
        assert_eq!(recovered.to_vec1::<f32>()?, vec![3.0, 4.0]);
        assert_eq!(reg.len(), 1);
        drop(recovered);
        assert_eq!(reg.prune(), 0);
        assert_eq!(reg.entries(), 0);
        Ok(())
    }

    #[test]
    fn same_fast_and_slow_identity_does_not_deadlock() -> Result<()> {
        let reg: Registry<Tensor> = Registry::default();
        let id = content(b"identical-fast-slow");
        let meta = Meta::with_device_label(DType::F32, &[2], "Cuda(0)");

        let t1 = reg.share(
            Some(id.clone()),
            meta.clone(),
            || Ok(Some(id.clone())),
            || Tensor::new(&[1f32, 2.], &Device::Cpu),
        )?;
        let t2 = reg.share(
            Some(id.clone()),
            meta,
            || Ok(Some(id)),
            || Err(Error::Msg("must hit cached entry".into())),
        )?;
        assert!(t1.shares_storage(&t2));
        assert_eq!(reg.len(), 1);
        drop((t1, t2));
        assert_eq!(reg.prune(), 0);
        Ok(())
    }

    #[test]
    fn explicit_prune_and_physical_unload() -> Result<()> {
        struct TrackedAlloc {
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedAlloc {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        #[derive(Clone)]
        struct TrackedStrong(Arc<TrackedAlloc>);
        impl Strong for TrackedStrong {
            type Weak = Weak<TrackedAlloc>;
            fn downgrade(&self) -> Self::Weak {
                Arc::downgrade(&self.0)
            }
            fn upgrade(weak: &Self::Weak) -> Option<Self> {
                weak.upgrade().map(TrackedStrong)
            }
            fn is_alive(weak: &Self::Weak) -> bool {
                weak.strong_count() > 0
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let tracked_reg: Registry<TrackedStrong> = Registry::default();
        let id = content(b"physical-unload-payload");
        let meta = Meta::with_device_label(DType::F32, &[4], "Cuda(0)");

        let h1 = tracked_reg.share(
            Some(id.clone()),
            meta.clone(),
            || Ok(None),
            || {
                Ok(TrackedStrong(Arc::new(TrackedAlloc {
                    drops: Arc::clone(&drops),
                })))
            },
        )?;
        let h2 = tracked_reg.share(
            Some(id),
            meta,
            || Ok(None),
            || Err(Error::Msg("must reuse resident handle".into())),
        )?;
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(tracked_reg.len(), 1);
        assert_eq!(tracked_reg.entries(), 1);

        drop(h1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(tracked_reg.len(), 1);

        // Dropping the last strong handle physically runs Drop immediately without holding storage.
        drop(h2);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(tracked_reg.len(), 0);
        // Tombstone remains until explicit prune (or next insert); prune clears it immediately.
        assert_eq!(tracked_reg.entries(), 1);
        assert_eq!(tracked_reg.prune(), 0);
        assert_eq!(tracked_reg.entries(), 0);

        // Verify the same WeakTensor + explicit prune lifecycle for dense Tensors.
        let dense_reg: Registry<Tensor> = Registry::default();
        let t = dense_reg.share(
            Some(content(b"dense-unload")),
            Meta::with_device_label(DType::F32, &[4], "Cuda(0)"),
            || Ok(None),
            || Tensor::ones(4, DType::F32, &Device::Cpu),
        )?;
        let weak = t.downgrade();
        assert!(weak.is_alive());
        assert_eq!(dense_reg.len(), 1);
        assert_eq!(dense_reg.entries(), 1);
        drop(t);
        assert!(!weak.is_alive());
        assert!(weak.upgrade().is_none());
        assert_eq!(dense_reg.len(), 0);
        assert_eq!(dense_reg.entries(), 1);
        assert_eq!(dense_reg.prune(), 0);
        assert_eq!(dense_reg.entries(), 0);
        Ok(())
    }

    #[test]
    fn weak_tensor_storage_identity_and_cow_semantics() -> Result<()> {
        let reg: Registry<Tensor> = Registry::default();
        let cpu = Device::Cpu;
        let id = content(b"shared-immutable-weight");
        let meta = Meta::with_device_label(DType::F32, &[2, 2], "Cuda(0)");

        let shared = reg.share(
            Some(id.clone()),
            meta.clone(),
            || Ok(None),
            || Tensor::new(&[1f32, 2., 3., 4.], &cpu)?.reshape((2, 2)),
        )?;
        let shared2 = reg.share(
            Some(id),
            meta,
            || Ok(None),
            || Err(Error::Msg("must hit cache".into())),
        )?;

        // Clones and zero-copy views share the underlying storage allocation.
        assert!(shared.shares_storage(&shared2));
        let view = shared.reshape(4)?;
        assert!(shared.shares_storage(&view));

        // Explicit copy and Var::from_tensor allocate private storage (never mutate shared weight).
        let copied = shared.copy()?;
        assert!(!shared.shares_storage(&copied));
        let var = Var::from_tensor(&shared)?;
        assert!(!shared.shares_storage(var.as_tensor()));
        var.set(&Tensor::zeros((2, 2), DType::F32, &cpu)?)?;
        assert_eq!(
            shared.flatten_all()?.to_vec1::<f32>()?,
            vec![1., 2., 3., 4.]
        );
        assert_eq!(
            shared2.flatten_all()?.to_vec1::<f32>()?,
            vec![1., 2., 3., 4.]
        );

        // Mutable Var tensors (`is_variable() == true`) must never enter the shared registry.
        let var_reg: Registry<Tensor> = Registry::default();
        let var_id = content(b"mutable-var");
        let var_meta = Meta::with_device_label(DType::F32, &[2], "Cuda(0)");
        let v1 = var_reg.share(
            Some(var_id.clone()),
            var_meta.clone(),
            || Ok(None),
            || Ok(Var::zeros(2, DType::F32, &cpu)?.as_tensor().clone()),
        )?;
        let v2 = var_reg.share(
            Some(var_id),
            var_meta,
            || Ok(None),
            || Ok(Var::zeros(2, DType::F32, &cpu)?.as_tensor().clone()),
        )?;
        assert!(!v1.shares_storage(&v2));
        assert_eq!(var_reg.len(), 0);
        assert_eq!(var_reg.entries(), 0);

        // Dropping strong Tensor handles expires WeakTensor even while a reshaped view keeps the
        // underlying storage buffer readable until the view itself is dropped.
        let weak = shared.downgrade();
        drop((shared, shared2));
        assert!(!weak.is_alive());
        assert!(weak.upgrade().is_none());
        assert_eq!(reg.len(), 0);
        assert_eq!(reg.prune(), 0);
        assert_eq!(view.to_vec1::<f32>()?, vec![1., 2., 3., 4.]);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn checkpoint_replacement_invalidates_real_file_id() -> Result<()> {
        let dir = TestDir::new("replace");
        let reg: Registry<Tensor> = Registry::default();
        let cpu = Device::Cpu;
        let path = dir.path().join("shard.safetensors");
        let meta = Meta::with_device_label(DType::F32, &[2, 2], "Cuda(0)");

        std::fs::write(&path, b"checkpoint-v1-bytes")?;
        let fid1 = path_id(&path).expect("unix file id");
        let id1 = Identity::Named {
            file: fid1,
            name: "model.layers.0.weight".into(),
        };
        let t1 = reg.share(
            Some(id1),
            meta.clone(),
            || Ok(None),
            || Tensor::ones((2, 2), DType::F32, &cpu),
        )?;

        // Overwrite file in place with a different size/payload (same path/inode on Unix).
        std::fs::write(&path, b"checkpoint-v2-bytes-longer-payload")?;
        let fid2 = path_id(&path).expect("unix file id");
        assert_ne!(fid1, fid2);

        let id2 = Identity::Named {
            file: fid2,
            name: "model.layers.0.weight".into(),
        };
        // Even while t1 is still alive, replaced checkpoint must load a fresh tensor.
        let t2 = reg.share(
            Some(id2),
            meta,
            || Ok(None),
            || &Tensor::ones((2, 2), DType::F32, &cpu)? * 5.0,
        )?;
        assert!(!t1.shares_storage(&t2));
        assert_eq!(t2.flatten_all()?.to_vec1::<f32>()?, vec![5.0; 4]);
        drop((t1, t2));
        assert_eq!(reg.prune(), 0);
        assert_eq!(reg.entries(), 0);
        Ok(())
    }
}
