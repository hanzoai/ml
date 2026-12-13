//! Process-wide registry of quantized tensors already resident on a device, keyed by the
//! blake3 of their bytes plus dtype, shape and device. A hit hands back a [`QTensor::share`]
//! handle, so models whose checkpoints repeat a tensor hold it once.
//!
//! Shared tensors live for the process: weights are immutable and the registry owns one
//! handle per distinct tensor.

use super::{GgmlDType, QTensor};
use crate::{Device, Result};
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

#[derive(PartialEq, Eq, Hash)]
pub(super) struct Key {
    digest: [u8; 32],
    dtype: GgmlDType,
    dims: Vec<usize>,
    device: String,
}

impl Key {
    pub(super) fn new(bytes: &[u8], dtype: GgmlDType, dims: &[usize], device: &Device) -> Self {
        Self {
            digest: *blake3::hash(bytes).as_bytes(),
            dtype,
            dims: dims.to_vec(),
            device: format!("{:?}", device.location()),
        }
    }
}

static RESIDENT: LazyLock<Mutex<HashMap<Key, QTensor>>> = LazyLock::new(Default::default);

/// Number of distinct tensors held by the registry.
pub fn resident_count() -> usize {
    RESIDENT.lock().map(|m| m.len()).unwrap_or(0)
}

pub(super) fn get_or_load(key: Key, load: impl FnOnce() -> Result<QTensor>) -> Result<QTensor> {
    let lock = || {
        RESIDENT
            .lock()
            .map_err(|e| crate::Error::Msg(format!("resident registry poisoned: {e}")))
    };
    if let Some(t) = lock()?.get(&key) {
        return Ok(t.share());
    }
    // Load outside the lock: a device upload must not serialise unrelated loads. A racing
    // duplicate is dropped in favour of the first insert.
    let loaded = load()?;
    let mut map = lock()?;
    Ok(map.entry(key).or_insert(loaded).share())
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
            ct.tensor_infos[n].read_mmap_shared(&mm, ct.tensor_data_offset, &dev)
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
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
