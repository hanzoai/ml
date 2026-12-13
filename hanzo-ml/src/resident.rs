//! Weak-reference registry for resident dense [`Tensor`] weights shared across co-loaded models.
//!
//! Entries are stored as [`WeakTensor`] so unloading a model releases unshared device allocations
//! immediately. Concurrent loads for the same key are deduplicated via per-key single-flight
//! coordination (only one loader runs while peers await its result; unrelated keys still load in
//! parallel). [`WeakTensorRegistry::get_or_load`] enforces a GPU-only guard (`!device.is_cpu()`),
//! preventing transient CPU staging buffers from entering or polluting the cache.

use crate::{DType, Device, Error, Result, Tensor, WeakTensor};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Condvar, LazyLock, Mutex};

/// Verified on-disk file fingerprint `(dev, ino, size, mtime_ns)`.
///
/// Including `size` and `mtime_ns` ensures that in-place checkpoint replacement or inode reuse
/// invalidates cached entries instead of serving stale tensor weights.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileFingerprint {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: u128,
}

impl FileFingerprint {
    /// Capture `(dev, ino, size, mtime_ns)` from an open file handle.
    #[cfg(unix)]
    pub fn from_file(file: &std::fs::File) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata().ok()?;
        let mtime_ns = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        Some(Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            mtime_ns,
        })
    }

    #[cfg(not(unix))]
    pub fn from_file(_file: &std::fs::File) -> Option<Self> {
        None
    }

    /// Capture `(dev, ino, size, mtime_ns)` from a filesystem path.
    pub fn from_path(path: &Path) -> Option<Self> {
        Self::from_file(&std::fs::File::open(path).ok()?)
    }
}

/// Content or verified file-slice identity of a tensor payload.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TensorIdentity {
    /// `blake3` digest of the raw tensor bytes.
    Content([u8; 32]),
    /// Verified file fingerprint plus byte range and tensor name within a shard.
    FileSlice {
        file: FileFingerprint,
        offset: u64,
        len: u64,
        name: String,
    },
}

/// Complete deduplication key for a resident dense tensor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorKey {
    pub identity: TensorIdentity,
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub device: String,
}

impl TensorKey {
    pub fn new(identity: TensorIdentity, dims: &[usize], dtype: DType, device: &Device) -> Self {
        Self {
            identity,
            dims: dims.to_vec(),
            dtype,
            device: format!("{:?}", device.location()),
        }
    }
}

/// Compute a `blake3` content identity for raw tensor bytes.
pub fn blake3_identity(bytes: &[u8]) -> TensorIdentity {
    TensorIdentity::Content(*blake3::hash(bytes).as_bytes())
}

enum InFlightState {
    Pending,
    Ready(Tensor),
    Failed,
}

type InFlightSlot = Arc<(Mutex<InFlightState>, Condvar)>;

enum Entry {
    Loading(InFlightSlot),
    Live(WeakTensor),
}

struct InFlightGuard<'a> {
    map: &'a Mutex<HashMap<TensorKey, Entry>>,
    key: TensorKey,
    slot: InFlightSlot,
    completed: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        if let Ok(mut map) = self.map.lock() {
            let remove = matches!(
                map.get(&self.key),
                Some(Entry::Loading(existing)) if Arc::ptr_eq(existing, &self.slot)
            );
            if remove {
                map.remove(&self.key);
            }
        }
        if let Ok(mut state) = self.slot.0.lock() {
            *state = InFlightState::Failed;
            self.slot.1.notify_all();
        }
    }
}

/// Process-wide weak registry for dense resident tensors (e.g. safetensors / NVFP4 shards)
/// with per-key single-flight load deduplication.
pub struct WeakTensorRegistry {
    map: Mutex<HashMap<TensorKey, Entry>>,
}

impl Default for WeakTensorRegistry {
    fn default() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
        }
    }
}

impl WeakTensorRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of tensors currently alive in this registry.
    pub fn len(&self) -> usize {
        self.map
            .lock()
            .map(|m| {
                m.values()
                    .filter(|e| matches!(e, Entry::Live(w) if w.is_alive()))
                    .count()
            })
            .unwrap_or(0)
    }

    /// Returns `true` when no live tensors are tracked.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove expired weak entries and return the number of remaining entries.
    pub fn prune(&self) -> usize {
        self.map
            .lock()
            .map(|mut m| {
                m.retain(|_, e| match e {
                    Entry::Live(w) => w.is_alive(),
                    Entry::Loading(_) => true,
                });
                m.len()
            })
            .unwrap_or(0)
    }

    /// Reuse a resident non-CPU [`Tensor`] matching `key`, or load and register a weak handle.
    ///
    /// CPU loads (`device.is_cpu()`) bypass the registry completely so transient CPU staging
    /// tensors never enter or leak into the resident map.
    pub fn get_or_load(
        &self,
        device: &Device,
        key: TensorKey,
        load: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Tensor> {
        if device.is_cpu() {
            return load();
        }
        self.get_or_load_inner(key, load)
    }

    fn get_or_load_inner(
        &self,
        key: TensorKey,
        load: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Tensor> {
        let lock = || {
            self.map
                .lock()
                .map_err(|e| Error::Msg(format!("dense resident registry poisoned: {e}")))
        };

        enum Lookup {
            Hit(Tensor),
            Wait(InFlightSlot),
            Leader(InFlightSlot),
        }

        // Single-flight loop: if another thread is currently loading `key`, await its result
        // instead of allocating a duplicate tensor.
        let slot = loop {
            let action = {
                let mut map = lock()?;
                match map.get(&key) {
                    Some(Entry::Live(w)) => {
                        if let Some(existing) = w.upgrade() {
                            Lookup::Hit(existing)
                        } else {
                            map.retain(|_, e| match e {
                                Entry::Live(w) => w.is_alive(),
                                Entry::Loading(_) => true,
                            });
                            let slot: InFlightSlot =
                                Arc::new((Mutex::new(InFlightState::Pending), Condvar::new()));
                            map.insert(key.clone(), Entry::Loading(Arc::clone(&slot)));
                            Lookup::Leader(slot)
                        }
                    }
                    Some(Entry::Loading(existing)) => Lookup::Wait(Arc::clone(existing)),
                    None => {
                        map.retain(|_, e| match e {
                            Entry::Live(w) => w.is_alive(),
                            Entry::Loading(_) => true,
                        });
                        let slot: InFlightSlot =
                            Arc::new((Mutex::new(InFlightState::Pending), Condvar::new()));
                        map.insert(key.clone(), Entry::Loading(Arc::clone(&slot)));
                        Lookup::Leader(slot)
                    }
                }
            };

            match action {
                Lookup::Hit(existing) => return Ok(existing),
                Lookup::Wait(existing) => {
                    let (mu, cvar) = &*existing;
                    let mut st = mu
                        .lock()
                        .map_err(|e| Error::Msg(format!("in-flight slot poisoned: {e}")))?;
                    while matches!(*st, InFlightState::Pending) {
                        st = cvar
                            .wait(st)
                            .map_err(|e| Error::Msg(format!("in-flight condvar poisoned: {e}")))?;
                    }
                    match &*st {
                        InFlightState::Ready(t) => return Ok(t.clone()),
                        InFlightState::Failed => continue,
                        InFlightState::Pending => unreachable!(),
                    }
                }
                Lookup::Leader(slot) => break slot,
            }
        };

        let mut guard = InFlightGuard {
            map: &self.map,
            key: key.clone(),
            slot: Arc::clone(&slot),
            completed: false,
        };

        // Load outside the registry lock so unrelated keys still load concurrently.
        let loaded = load()?;

        {
            let mut map = lock()?;
            map.retain(|_, e| match e {
                Entry::Live(w) => w.is_alive(),
                Entry::Loading(_) => true,
            });
            map.insert(key, Entry::Live(loaded.downgrade()));
        }
        {
            let (mu, cvar) = &*slot;
            let mut st = mu
                .lock()
                .map_err(|e| Error::Msg(format!("in-flight slot poisoned: {e}")))?;
            *st = InFlightState::Ready(loaded.clone());
            cvar.notify_all();
        }
        guard.completed = true;
        Ok(loaded)
    }
}

static DENSE_TENSORS: LazyLock<WeakTensorRegistry> = LazyLock::new(WeakTensorRegistry::new);

/// Global GPU-only weak registry for co-resident dense tensors.
pub fn dense_tensors() -> &'static WeakTensorRegistry {
    &DENSE_TENSORS
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    struct TestDir(std::path::PathBuf);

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

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn cpu_staging_is_never_retained() -> Result<()> {
        let reg = WeakTensorRegistry::new();
        let cpu = Device::Cpu;
        let key = TensorKey::new(blake3_identity(b"weights"), &[2, 2], DType::F32, &cpu);
        let loads = AtomicUsize::new(0);

        let t1 = reg.get_or_load(&cpu, key.clone(), || {
            loads.fetch_add(1, Ordering::SeqCst);
            Tensor::ones((2, 2), DType::F32, &cpu)
        })?;
        let t2 = reg.get_or_load(&cpu, key, || {
            loads.fetch_add(1, Ordering::SeqCst);
            Tensor::ones((2, 2), DType::F32, &cpu)
        })?;

        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert!(!t1.shares_storage(&t2));
        assert_eq!(reg.len(), 0);
        assert_eq!(reg.prune(), 0);
        Ok(())
    }

    #[test]
    fn dedup_key_respects_content_shape_dtype_and_device() -> Result<()> {
        let reg = WeakTensorRegistry::new();
        let cpu = Device::Cpu;
        let digest = blake3_identity(b"same-payload");

        let mk_key =
            |id: TensorIdentity, dims: &[usize], dtype: DType, dev_label: &str| TensorKey {
                identity: id,
                dims: dims.to_vec(),
                dtype,
                device: dev_label.to_string(),
            };

        let k_base = mk_key(digest.clone(), &[2, 2], DType::F32, "Cuda(0)");
        let k_diff_content = mk_key(
            blake3_identity(b"other-payload"),
            &[2, 2],
            DType::F32,
            "Cuda(0)",
        );
        let k_diff_shape = mk_key(digest.clone(), &[4], DType::F32, "Cuda(0)");
        let k_diff_dtype = mk_key(digest.clone(), &[2, 2], DType::F16, "Cuda(0)");
        let k_diff_device = mk_key(digest, &[2, 2], DType::F32, "Cuda(1)");

        let a = reg.get_or_load_inner(k_base.clone(), || {
            Tensor::new(&[1f32, 2., 3., 4.], &cpu)?.reshape((2, 2))
        })?;
        // Identical key reuses storage without invoking loader.
        let b = reg.get_or_load_inner(k_base, || Err(Error::Msg("must not reload".into())))?;
        assert!(a.shares_storage(&b));
        assert_eq!(a.id(), b.id());

        let c_content = reg.get_or_load_inner(k_diff_content, || {
            Tensor::new(&[5f32, 6., 7., 8.], &cpu)?.reshape((2, 2))
        })?;
        let c_shape =
            reg.get_or_load_inner(k_diff_shape, || Tensor::new(&[1f32, 2., 3., 4.], &cpu))?;
        let c_dtype =
            reg.get_or_load_inner(k_diff_dtype, || Tensor::ones((2, 2), DType::F16, &cpu))?;
        let c_device = reg.get_or_load_inner(k_diff_device, || {
            Tensor::new(&[1f32, 2., 3., 4.], &cpu)?.reshape((2, 2))
        })?;

        assert!(!a.shares_storage(&c_content));
        assert!(!a.shares_storage(&c_shape));
        assert!(!a.shares_storage(&c_dtype));
        assert!(!a.shares_storage(&c_device));
        assert_eq!(reg.len(), 5);

        drop((a, b, c_content, c_shape, c_dtype, c_device));
        assert_eq!(reg.len(), 0);
        assert_eq!(reg.prune(), 0);
        Ok(())
    }

    #[test]
    fn load_unload_100_cycles_leaks_zero_entries() -> Result<()> {
        let reg = WeakTensorRegistry::new();
        let cpu = Device::Cpu;

        for i in 0..100usize {
            let payload = format!("tensor-cycle-{i}");
            let key = TensorKey {
                identity: blake3_identity(payload.as_bytes()),
                dims: vec![4],
                dtype: DType::F32,
                device: "Cuda(0)".to_string(),
            };
            let t1 =
                reg.get_or_load_inner(key.clone(), || Tensor::new(&[i as f32, 1., 2., 3.], &cpu))?;
            let t2 =
                reg.get_or_load_inner(key, || Err(Error::Msg("must hit weak cache".into())))?;
            assert!(t1.shares_storage(&t2));
            assert_eq!(reg.len(), 1);
            let weak = t1.downgrade();
            assert!(weak.is_alive());
            drop((t1, t2));
            assert!(!weak.is_alive());
            assert!(weak.upgrade().is_none());
            assert_eq!(reg.len(), 0);
        }

        // Next prune leaves zero live or dead tombstone entries.
        assert_eq!(reg.prune(), 0);
        Ok(())
    }

    #[test]
    fn concurrent_single_flight_allocates_once() -> Result<()> {
        let reg = Arc::new(WeakTensorRegistry::new());
        let key = TensorKey {
            identity: blake3_identity(b"single-flight-tensor"),
            dims: vec![4],
            dtype: DType::F32,
            device: "Cuda(0)".into(),
        };
        let n_threads = 8usize;
        let barrier = Arc::new(Barrier::new(n_threads));
        let loads = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let reg = Arc::clone(&reg);
            let key = key.clone();
            let barrier = Arc::clone(&barrier);
            let loads = Arc::clone(&loads);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                reg.get_or_load_inner(key, || {
                    loads.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    Tensor::new(&[1f32, 2., 3., 4.], &Device::Cpu)
                })
            }));
        }

        let tensors: Vec<Tensor> = handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked").unwrap())
            .collect();

        assert_eq!(
            loads.load(Ordering::SeqCst),
            1,
            "single-flight must run loader exactly once across concurrent callers"
        );
        for t in &tensors[1..] {
            assert!(tensors[0].shares_storage(t));
            assert_eq!(tensors[0].id(), t.id());
        }
        assert_eq!(reg.len(), 1);
        drop(tensors);
        assert_eq!(reg.len(), 0);
        assert_eq!(reg.prune(), 0);
        Ok(())
    }

    #[test]
    fn single_flight_leader_error_wakes_waiters_and_recovers() -> Result<()> {
        let reg = Arc::new(WeakTensorRegistry::new());
        let key = TensorKey {
            identity: blake3_identity(b"single-flight-fail-recover"),
            dims: vec![2],
            dtype: DType::F32,
            device: "Cuda(0)".into(),
        };
        let attempts = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(2));

        let reg_a = Arc::clone(&reg);
        let key_a = key.clone();
        let bar_a = Arc::clone(&barrier);
        let att_a = Arc::clone(&attempts);
        let h1 = std::thread::spawn(move || {
            bar_a.wait();
            reg_a.get_or_load_inner(key_a, || {
                let n = att_a.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(20));
                if n == 0 {
                    Err(Error::Msg("transient load error".into()))
                } else {
                    Tensor::new(&[9f32, 10.], &Device::Cpu)
                }
            })
        });

        let reg_b = Arc::clone(&reg);
        let key_b = key;
        let bar_b = Arc::clone(&barrier);
        let att_b = Arc::clone(&attempts);
        let h2 = std::thread::spawn(move || {
            bar_b.wait();
            reg_b.get_or_load_inner(key_b, || {
                let n = att_b.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    Err(Error::Msg("transient load error".into()))
                } else {
                    Tensor::new(&[9f32, 10.], &Device::Cpu)
                }
            })
        });

        let r1 = h1.join().unwrap();
        let r2 = h2.join().unwrap();
        // Exactly one leader fails on attempt 0; the woken waiter retries on attempt 1 and succeeds.
        assert!(r1.is_ok() ^ r2.is_ok());
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        drop((r1, r2));
        assert_eq!(reg.prune(), 0);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn checkpoint_replacement_invalidates_file_fingerprint() -> Result<()> {
        let dir = TestDir::new("replace");
        let reg = WeakTensorRegistry::new();
        let cpu = Device::Cpu;
        let path = dir.path().join("shard.safetensors");

        std::fs::write(&path, b"checkpoint-v1-bytes")?;
        let fp1 = FileFingerprint::from_path(&path).expect("unix fingerprint");
        let k1 = TensorKey {
            identity: TensorIdentity::FileSlice {
                file: fp1.clone(),
                offset: 0,
                len: 16,
                name: "model.layers.0.weight".into(),
            },
            dims: vec![2, 2],
            dtype: DType::F32,
            device: "Cuda(0)".into(),
        };
        let t1 = reg.get_or_load_inner(k1, || Tensor::ones((2, 2), DType::F32, &cpu))?;

        // Overwrite file in place with a different size/payload (same inode on Unix).
        std::fs::write(&path, b"checkpoint-v2-bytes-longer-payload")?;
        let fp2 = FileFingerprint::from_path(&path).expect("unix fingerprint");
        assert_ne!(fp1, fp2);

        let k2 = TensorKey {
            identity: TensorIdentity::FileSlice {
                file: fp2,
                offset: 0,
                len: 16,
                name: "model.layers.0.weight".into(),
            },
            dims: vec![2, 2],
            dtype: DType::F32,
            device: "Cuda(0)".into(),
        };
        // Even while t1 is still alive, replaced checkpoint must load a fresh tensor.
        let t2 = reg.get_or_load_inner(k2, || &Tensor::ones((2, 2), DType::F32, &cpu)? * 5.0)?;
        assert!(!t1.shares_storage(&t2));
        assert_eq!(t2.flatten_all()?.to_vec1::<f32>()?, vec![5.0; 4]);
        drop((t1, t2));
        assert_eq!(reg.prune(), 0);
        Ok(())
    }
}
