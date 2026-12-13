//! Process-wide registry of quantized tensors already resident on a device, keyed by the
//! blake3 of their bytes plus dtype, shape and device. A hit hands back a [`QTensor::share`]
//! handle, so models whose checkpoints repeat a tensor hold it once.
//!
//! The registry holds weak references: a tensor lives while any model holds it.

use super::{GgmlDType, QStorage, QTensor};
use crate::{Device, Result, Shape};
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, Weak};

#[derive(PartialEq, Eq, Hash)]
pub(super) struct Key {
    digest: [u8; 32],
    dtype: GgmlDType,
    dims: Vec<usize>,
    device: String,
}

impl Key {
    pub(super) fn new(digest: [u8; 32], dtype: GgmlDType, dims: &[usize], device: &Device) -> Self {
        Self {
            digest,
            dtype,
            dims: dims.to_vec(),
            device: format!("{:?}", device.location()),
        }
    }
}

/// Weak, so a tensor no model holds any more is freed and its entry pruned.
static RESIDENT: LazyLock<Mutex<HashMap<Key, Weak<QStorage>>>> = LazyLock::new(Default::default);

/// Number of distinct tensors still held by at least one model.
pub fn resident_count() -> usize {
    RESIDENT
        .lock()
        .map(|m| m.values().filter(|w| w.strong_count() > 0).count())
        .unwrap_or(0)
}

pub(super) fn get_or_load(
    key: Key,
    shape: Shape,
    load: impl FnOnce() -> Result<QTensor>,
) -> Result<QTensor> {
    let lock = || {
        RESIDENT
            .lock()
            .map_err(|e| crate::Error::Msg(format!("resident registry poisoned: {e}")))
    };
    if let Some(s) = lock()?.get(&key).and_then(Weak::upgrade) {
        return Ok(QTensor::from_shared(s, shape));
    }
    // Load outside the lock: a device upload must not serialise unrelated loads. A racing
    // duplicate yields to whichever insert is still alive.
    let loaded = load()?;
    let mut map = lock()?;
    map.retain(|_, w| w.strong_count() > 0);
    if let Some(s) = map.get(&key).and_then(Weak::upgrade) {
        return Ok(QTensor::from_shared(s, shape));
    }
    map.insert(key, std::sync::Arc::downgrade(loaded.storage_arc()));
    Ok(loaded)
}

/// Per-file tensor digests cached at `<file>.blake3.json`, valid while the file's size and
/// mtime are unchanged, so a restart does not re-hash tens of GB.
pub struct Sidecar {
    path: std::path::PathBuf,
    size: u64,
    mtime_ns: u128,
    digests: HashMap<String, String>,
    dirty: bool,
}

fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

impl Sidecar {
    /// Open the sidecar for `file`. A missing, unreadable or stale sidecar starts empty.
    pub fn open(file: &std::path::Path) -> Result<Self> {
        let meta = std::fs::metadata(file)?;
        let size = meta.len();
        let mtime_ns = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| crate::Error::Msg(e.to_string()))?
            .as_nanos();
        let mut path = file.as_os_str().to_owned();
        path.push(".blake3.json");
        let path = std::path::PathBuf::from(path);
        let digests = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .filter(|v| {
                v["size"].as_u64() == Some(size)
                    && v["mtime_ns"].as_str() == Some(&mtime_ns.to_string())
            })
            .and_then(|v| serde_json::from_value(v["digests"].clone()).ok())
            .unwrap_or_default();
        Ok(Self {
            path,
            size,
            mtime_ns,
            digests,
            dirty: false,
        })
    }

    pub fn get(&self, name: &str) -> Option<[u8; 32]> {
        self.digests.get(name).and_then(|h| unhex(h))
    }

    pub fn put(&mut self, name: &str, digest: [u8; 32]) {
        if self
            .digests
            .insert(name.to_string(), hex(&digest))
            .is_none()
        {
            self.dirty = true;
        }
    }

    /// Write the sidecar atomically (temp file, then rename). A read-only directory is not an
    /// error: the digests are recomputed next load.
    pub fn save(&mut self) -> Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let body = serde_json::json!({
            "size": self.size,
            "mtime_ns": self.mtime_ns.to_string(),
            "digests": self.digests,
        });
        let mut tmp = self.path.as_os_str().to_owned();
        tmp.push(format!(".tmp{}", std::process::id()));
        let tmp = std::path::PathBuf::from(tmp);
        let written = std::fs::write(
            &tmp,
            serde_json::to_vec(&body).map_err(|e| crate::Error::Msg(e.to_string()))?,
        )
        .and_then(|_| std::fs::rename(&tmp, &self.path));
        match written {
            Ok(()) => {
                self.dirty = false;
                Ok(())
            }
            Err(_) => {
                let _ = std::fs::remove_file(&tmp);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::gguf_file::Content;
    use crate::Tensor;

    fn gguf_with(
        dir: &std::path::Path,
        name: &str,
        vals: &[(&str, &Tensor)],
    ) -> std::path::PathBuf {
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        let qts: Vec<_> = vals
            .iter()
            .map(|(n, t)| (*n, QTensor::quantize(t, GgmlDType::Q8_0).unwrap()))
            .collect();
        let refs: Vec<_> = qts.iter().map(|(n, q)| (*n, q)).collect();
        crate::quantized::gguf_file::write(&mut f, &[], &refs).unwrap();
        path
    }

    #[test]
    fn identical_tensors_share_storage_and_differing_ones_do_not() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("hanzo-resident-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let dev = Device::Cpu;
        let same = Tensor::arange(0f32, 64., &dev)?.reshape((2, 32))?;
        let a_only = (&same + 1.0)?;
        let b_only = (&same + 2.0)?;
        // Different files and layouts; one tensor has identical bytes.
        let pa = gguf_with(&dir, "a.gguf", &[("x", &a_only), ("shared", &same)]);
        let pb = gguf_with(&dir, "b.gguf", &[("shared", &same), ("x", &b_only)]);

        let before = resident_count();
        let load = |p: &std::path::Path, n: &str| -> Result<QTensor> {
            let (ct, mm) = Content::read_mmap(p)?;
            ct.tensor_infos[n].read_mmap_shared(&mm, ct.tensor_data_offset, &dev, None)
        };
        let sa = load(&pa, "shared")?;
        let sb = load(&pb, "shared")?;
        assert!(sa.shares_storage(&sb));
        let xa = load(&pa, "x")?;
        let xb = load(&pb, "x")?;
        assert!(!xa.shares_storage(&xb));
        assert_eq!(resident_count(), before + 3);
        assert_eq!(
            sa.dequantize(&dev)?.to_vec2::<f32>()?,
            sb.dequantize(&dev)?.to_vec2::<f32>()?
        );
        // Dropping every holder frees the tensor; the registry does not keep it alive.
        drop((sa, sb, xa, xb));
        assert_eq!(resident_count(), before);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn sidecar_roundtrips_and_goes_stale_on_change() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("hanzo-sidecar-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let file = dir.join("m.gguf");
        std::fs::write(&file, b"0123456789")?;
        let mut s = Sidecar::open(&file)?;
        assert!(s.get("w").is_none());
        s.put("w", [7u8; 32]);
        s.save()?;
        assert_eq!(Sidecar::open(&file)?.get("w"), Some([7u8; 32]));
        // A different size invalidates it.
        std::fs::write(&file, b"01234567890")?;
        assert!(Sidecar::open(&file)?.get("w").is_none());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
