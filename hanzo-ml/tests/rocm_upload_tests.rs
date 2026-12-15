//! Uploads go through a pinned ring and are enqueued on the stream (`RocmDevice::clone_htod`).
//! Every upload must read back exactly: queued behind busy work, after the ring wraps while
//! older uploads are still alive, consumed by a kernel straight away, and past the ring's chunk.
#![cfg(feature = "rocm")]

use hanzo_ml::{DType, Device, Result, Tensor};

const BUSY: usize = 100;

// Elements (u32/f32), up to the ring's 1 MiB chunk.
const SIZES: [usize; 6] = [1, 7, 300, 4096, 65_537, 1 << 18];
// Past the chunk: the blocking copy.
const LARGE: usize = (1 << 18) + 1;

fn pattern(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|j| j.wrapping_mul(2_654_435_761).wrapping_add(salt))
        .collect()
}

/// Uploads of three laps of the ring, as (tensor, expected) pairs.
fn upload_laps(dev: &Device) -> Result<Vec<(Tensor, Vec<u32>)>> {
    let mut kept = Vec::new();
    let (mut bytes, mut i) = (0usize, 0u32);
    while bytes < 24 << 20 {
        let v = pattern(SIZES[i as usize % SIZES.len()], i);
        bytes += v.len() * 4;
        kept.push((Tensor::from_vec(v.clone(), v.len(), dev)?, v));
        i += 1;
    }
    Ok(kept)
}

#[test]
fn uploads_read_back_exactly() -> Result<()> {
    let dev = Device::new_rocm(0)?;
    // Fill the allocator's pool first: a fresh `hipMalloc` synchronizes and would hide the race.
    drop(upload_laps(&dev)?);
    let busy = Tensor::ones((2048, 2048), DType::F32, &dev)?;
    busy.matmul(&busy)?;
    dev.synchronize()?;
    // Every upload below is enqueued while the device is still behind, so the ring laps before
    // the first of them runs and must wait rather than overwrite.
    for _ in 0..BUSY {
        busy.matmul(&busy)?;
    }
    let kept = upload_laps(&dev)?;
    for (t, v) in &kept {
        assert_eq!(&t.to_vec1::<u32>()?, v);
    }
    Ok(())
}

#[test]
fn upload_feeds_the_next_kernel() -> Result<()> {
    let dev = Device::new_rocm(0)?;
    for n in SIZES.into_iter().chain([LARGE]) {
        let v: Vec<f32> = (0..n).map(|j| (j % 1000) as f32).collect();
        let t = (Tensor::from_vec(v.clone(), n, &dev)? + 1.0)?;
        let want: Vec<f32> = v.iter().map(|x| x + 1.0).collect();
        assert_eq!(t.to_vec1::<f32>()?, want);
    }
    Ok(())
}
