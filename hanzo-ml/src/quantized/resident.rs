//! Cached per-tensor digests for GGUF files; the registry itself is [`crate::resident`].

use crate::Result;
use std::collections::HashMap;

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
    use crate::quantized::{GgmlDType, QTensor};
    use crate::{Device, Tensor};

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

    fn fid(ino: u64) -> crate::resident::FileId {
        crate::resident::FileId {
            dev: 1,
            ino,
            size: 8,
            mtime_ns: 1,
        }
    }

    fn load(p: &std::path::Path, n: &str, dev: &Device) -> Result<QTensor> {
        let (ct, mm) = Content::read_mmap(p)?;
        let id = crate::resident::path_id(p);
        ct.tensor_infos[n].read_mmap_shared(&mm, ct.tensor_data_offset, dev, id, None)
    }

    #[test]
    fn same_file_and_cross_file_sharing_and_release() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("hanzo-resident-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let dev = Device::Cpu;
        let same = Tensor::arange(0f32, 64., &dev)?.reshape((2, 32))?;
        let pa = gguf_with(&dir, "a.gguf", &[("x", &(&same + 1.0)?), ("shared", &same)]);
        let pb = gguf_with(&dir, "b.gguf", &[("shared", &same), ("x", &(&same + 2.0)?)]);
        let hard = dir.join("a-link.gguf");
        std::fs::hard_link(&pa, &hard)?;

        // Same inode (hardlink): the fast path shares it without hashing.
        let a = load(&pa, "shared", &dev)?;
        let a2 = load(&hard, "shared", &dev)?;
        assert!(a.shares_storage(&a2));
        // Different files with identical bytes are NOT shared on CPU (no hashing there)...
        let b = load(&pb, "shared", &dev)?;
        assert!(!a.shares_storage(&b));
        // ...and are on a device where the content fallback runs. Exercised directly:
        let (ca, ma) = Content::read_mmap(&pa)?;
        let (cb, mb) = Content::read_mmap(&pb)?;
        let da = ca.tensor_infos["shared"].digest(&ma, ca.tensor_data_offset)?;
        let db = cb.tensor_infos["shared"].digest(&mb, cb.tensor_data_offset)?;
        assert_eq!(da, db);
        let dx = ca.tensor_infos["x"].digest(&ma, ca.tensor_data_offset)?;
        assert_ne!(da, dx);
        // Dropping every holder releases the weight.
        let before = crate::resident::quantized().len();
        drop((a, a2));
        assert!(crate::resident::quantized().len() < before);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn registry_content_fallback_shares_across_files() -> Result<()> {
        use crate::resident::{content, Identity, Meta, Registry};
        let reg: Registry<Tensor> = Registry::default();
        let dev = Device::Cpu;
        let meta = Meta::new(crate::DType::F32, &[2], &dev);
        let t = Tensor::new(&[1f32, 2.], &dev)?;
        let digest = content(b"same bytes");
        let first = reg.share(
            Some(Identity::Named {
                file: fid(1),
                name: "w".into(),
            }),
            meta.clone(),
            || Ok(Some(digest.clone())),
            || Ok(t.clone()),
        )?;
        // A different file (other inode) holding the same bytes loads nothing.
        let second = reg.share(
            Some(Identity::Named {
                file: fid(2),
                name: "w".into(),
            }),
            meta.clone(),
            || Ok(Some(digest.clone())),
            || Err(crate::Error::Msg("must not load".into())),
        )?;
        assert_eq!(first.id(), second.id());
        // Two file keys and one content key, all on one resident tensor.
        assert_eq!(reg.len(), 3);
        drop((first, second, t));
        assert_eq!(reg.len(), 0);
        Ok(())
    }

    /// Replacing a checkpoint in place changes its mtime/size: the old tensor is not reused.
    #[test]
    fn replaced_checkpoint_is_not_reused() -> Result<()> {
        use crate::resident::{Identity, Meta, Registry};
        let reg: Registry<Tensor> = Registry::default();
        let dev = Device::Cpu;
        let meta = Meta::new(crate::DType::F32, &[1], &dev);
        let old = crate::resident::FileId {
            dev: 1,
            ino: 5,
            size: 8,
            mtime_ns: 100,
        };
        let new = crate::resident::FileId {
            mtime_ns: 200,
            ..old
        };
        let held = reg.share(
            Some(Identity::Named {
                file: old,
                name: "w".into(),
            }),
            meta.clone(),
            || Ok(None),
            || Tensor::new(&[1f32], &dev),
        )?;
        let fresh = reg.share(
            Some(Identity::Named {
                file: new,
                name: "w".into(),
            }),
            meta,
            || Ok(None),
            || Tensor::new(&[2f32], &dev),
        )?;
        assert_ne!(held.id(), fresh.id());
        assert_eq!(fresh.to_vec1::<f32>()?, vec![2.0]);
        Ok(())
    }

    #[test]
    fn cpu_staging_is_never_retained() -> Result<()> {
        use crate::resident::{Identity, Meta, Registry};
        let reg: Registry<Tensor> = Registry::default();
        let dev = Device::Cpu;
        let mut loads = 0;
        let mut one = || {
            reg.share_gpu(
                &dev,
                Some(Identity::Named {
                    file: fid(1),
                    name: "w".into(),
                }),
                Meta::new(crate::DType::F32, &[2], &dev),
                || Ok(None),
                || {
                    loads += 1;
                    Tensor::new(&[1f32, 2.], &dev)
                },
            )
        };
        let (a, b) = (one()?, one()?);
        drop(one);
        assert_eq!(loads, 2, "CPU loads bypass the registry");
        assert!(!a.shares_storage(&b));
        assert_eq!((reg.len(), reg.entries()), (0, 0));
        Ok(())
    }

    /// Weights match only on identity, shape, dtype and device.
    #[test]
    fn key_respects_content_shape_and_dtype() -> Result<()> {
        use crate::resident::{content, Meta, Registry};
        let reg: Registry<Tensor> = Registry::default();
        let dev = Device::Cpu;
        let get = |bytes: &[u8], dtype: crate::DType, dims: &[usize]| {
            reg.share(
                None,
                Meta::new(dtype, dims, &dev),
                || Ok(Some(content(bytes))),
                || Tensor::zeros(dims, dtype, &dev),
            )
        };
        let a = get(b"x", crate::DType::F32, &[4])?;
        assert!(a.shares_storage(&get(b"x", crate::DType::F32, &[4])?));
        assert!(!a.shares_storage(&get(b"y", crate::DType::F32, &[4])?));
        assert!(!a.shares_storage(&get(b"x", crate::DType::F32, &[2, 2])?));
        assert!(!a.shares_storage(&get(b"x", crate::DType::F16, &[4])?));
        Ok(())
    }

    /// A loader that fails wakes its waiters; one of them loads instead.
    #[test]
    fn failed_leader_does_not_strand_waiters() -> Result<()> {
        use crate::resident::{Identity, Meta, Registry};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let reg: Registry<Tensor> = Registry::default();
        let dev = Device::Cpu;
        let attempts = AtomicUsize::new(0);
        let results: Vec<Result<Tensor>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..2)
                .map(|_| {
                    sc.spawn(|| {
                        reg.share(
                            Some(Identity::Named {
                                file: fid(7),
                                name: "w".into(),
                            }),
                            Meta::new(crate::DType::F32, &[1], &dev),
                            || Ok(None),
                            || {
                                let n = attempts.fetch_add(1, Ordering::SeqCst);
                                std::thread::sleep(std::time::Duration::from_millis(40));
                                if n == 0 {
                                    Err(crate::Error::Msg("first load fails".into()))
                                } else {
                                    Tensor::new(&[1f32], &dev)
                                }
                            },
                        )
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn concurrent_loads_of_one_weight_load_once() -> Result<()> {
        use crate::resident::{Identity, Meta, Registry};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let reg: Registry<Tensor> = Registry::default();
        let dev = Device::Cpu;
        let loads = AtomicUsize::new(0);
        let ids: Vec<_> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..8)
                .map(|_| {
                    sc.spawn(|| {
                        reg.share(
                            Some(Identity::Named {
                                file: fid(9),
                                name: "w".into(),
                            }),
                            Meta::new(crate::DType::F32, &[2], &dev),
                            || Ok(None),
                            || {
                                loads.fetch_add(1, Ordering::SeqCst);
                                std::thread::sleep(std::time::Duration::from_millis(50));
                                Tensor::new(&[1f32, 2.], &dev)
                            },
                        )
                        .unwrap()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(ids.iter().all(|t| t.id() == ids[0].id()));
        Ok(())
    }

    /// 100 load/unload cycles leave nothing resident and the map does not grow.
    #[test]
    fn hundred_load_unload_cycles_do_not_grow() -> Result<()> {
        use crate::resident::{Identity, Meta, Registry};
        let reg: Registry<Tensor> = Registry::default();
        let dev = Device::Cpu;
        for cycle in 0..100u64 {
            let t = reg.share(
                Some(Identity::Named {
                    file: fid(cycle),
                    name: "w".into(),
                }),
                Meta::new(crate::DType::F32, &[64], &dev),
                || Ok(None),
                || Tensor::zeros(64, crate::DType::F32, &dev),
            )?;
            assert_eq!(reg.len(), 1);
            drop(t);
            assert_eq!(
                reg.len(),
                0,
                "cycle {cycle}: weight still resident after unload"
            );
        }
        assert!(
            reg.entries() <= 1,
            "dead entries accumulated: {}",
            reg.entries()
        );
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
