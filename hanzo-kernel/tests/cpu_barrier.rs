//! Exercise repeated workgroup barriers on a reused CPU dispatch pool.
//! Each lane rotates its value through shared memory. The two waits per
//! round separate writers from readers and readers from the next writers.
#![cfg(feature = "cpu")]

use cubecl::cpu::{CpuDevice, CpuRuntime};
use hanzo_kernel::prelude::*;

#[kernel(targets(cpu), unchecked)]
fn rotate(out: &mut Array<u32>, #[comptime] width: usize, #[comptime] rounds: usize) {
    let lane = UNIT_POS as usize;
    let mut scratch = SharedMemory::<u32>::new(width);
    let mut value = ABSOLUTE_POS as u32 + 1u32;
    for _ in 0..rounds {
        scratch[lane] = value;
        sync_cube();
        value = scratch[(lane + 1usize) % width];
        sync_cube();
    }
    out[ABSOLUTE_POS] = value;
}

#[test]
fn reused_cpu_workers_sync_across_width_changes() {
    let client = CpuRuntime::client(&CpuDevice::default());
    let groups = 3;
    for (width, rounds) in [(1, 2), (32, 17), (7, 23), (128, 5), (1, 1), (32, 17)] {
        let len = groups * width;
        let out = client.create_from_slice(u32::as_bytes(&vec![0; len]));
        // Exactly one output slot and one scratch entry per lane.
        unsafe {
            rotate::launch_unchecked::<CpuRuntime>(
                &client,
                Grid::Static(groups as u32, 1, 1),
                Block::new_1d(width as u32),
                ArrayArg::from_raw_parts(out.clone(), len),
                width,
                rounds,
            );
        }
        let bytes = client.read_one_unchecked(out);
        let expected: Vec<u32> = (0..len)
            .map(|pos| (pos / width * width + (pos + rounds) % width + 1) as u32)
            .collect();
        assert_eq!(
            u32::from_bytes(&bytes),
            expected,
            "width {width}, rounds {rounds}"
        );
    }
}
