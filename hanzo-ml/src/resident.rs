//! The one registry of weights already resident on a device, shared across co-loaded models.
//!
//! A weight is named by its identity: `File` (inode, offset, length) or `Named` (inode plus
//! tensor name) is the fast path and needs no hashing; `Content` (blake3 of the bytes) finds
//! the same bytes in a different file. Entries are weak, so a weight no model holds is freed
//! and its entry pruned. Quantized GGUF tensors and dense safetensors tensors both go
//! through [`Registry::share`].

use crate::{Result, Tensor, WeakTensor};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

/// Where a weight's bytes come from.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Identity {
    /// A byte range of a file: `(st_dev, st_ino)`, offset, length.
    File {
        dev: u64,
        ino: u64,
        offset: u64,
        len: u64,
    },
    /// A named tensor of a file: `(st_dev, st_ino)` and the tensor's name.
    Named { dev: u64, ino: u64, name: String },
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
}

impl<S: Strong> Default for Registry<S> {
    fn default() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
        }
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

    fn find(&self, id: &Identity, meta: &Meta) -> Result<Option<S>> {
        Ok(self
            .lock()?
            .get(&(id.clone(), meta.clone()))
            .and_then(S::upgrade))
    }

    /// The weight named by `fast`, else by `slow()`, else `load()`ed and registered under both.
    /// `slow` runs only after `fast` misses; it returns `None` when there is no content
    /// identity to try (e.g. the weight is on the CPU, where hashing would fault the file in).
    pub fn share(
        &self,
        fast: Option<Identity>,
        meta: Meta,
        slow: impl FnOnce() -> Result<Option<Identity>>,
        load: impl FnOnce() -> Result<S>,
    ) -> Result<S> {
        if let Some(f) = &fast {
            if let Some(s) = self.find(f, &meta)? {
                return Ok(s);
            }
        }
        let slow = slow()?;
        if let Some(c) = &slow {
            if let Some(s) = self.find(c, &meta)? {
                if let Some(f) = fast {
                    self.lock()?.insert((f, meta), s.downgrade());
                }
                return Ok(s);
            }
        }
        // Load outside the lock: a device upload must not serialise unrelated loads.
        let loaded = load()?;
        let mut map = self.lock()?;
        map.retain(|_, w| S::is_alive(w));
        // A racing loader may have registered the same weight; keep the first.
        for id in fast.iter().chain(slow.iter()) {
            if let Some(s) = map.get(&(id.clone(), meta.clone())).and_then(S::upgrade) {
                return Ok(s);
            }
        }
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

/// `(st_dev, st_ino)` of an open file; `None` where the platform has no inode.
#[cfg(unix)]
pub fn file_id(file: &std::fs::File) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    file.metadata().ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(not(unix))]
pub fn file_id(_: &std::fs::File) -> Option<(u64, u64)> {
    None
}

/// `(st_dev, st_ino)` of a path.
pub fn path_id(path: &std::path::Path) -> Option<(u64, u64)> {
    file_id(&std::fs::File::open(path).ok()?)
}

/// The content identity of `bytes`.
pub fn content(bytes: &[u8]) -> Identity {
    Identity::Content(*blake3::hash(bytes).as_bytes())
}
