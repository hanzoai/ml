use cubecl_core::server::ExecutionMode;

use crate::compiler::{mlir_data::MlirData, mlir_engine::MlirEngine};
// HANZO PATCH: each dispatch owns its synchronisation. The JIT calls this
// no-argument symbol on a fixed worker thread. Use a blocking, reusable
// barrier so a workgroup wider than the host CPU can make progress.
use std::{
    cell::RefCell,
    sync::{Arc, Barrier, mpsc},
};

thread_local! {
    static CUBE: RefCell<Option<Arc<Barrier>>> = const { RefCell::new(None) };
}

pub extern "C" fn sync_cube() {
    CUBE.with_borrow(|barrier| {
        if let Some(barrier) = barrier {
            barrier.wait();
        }
    });
}

pub enum Message {
    ComputeTask(ComputeTask),
    EndTask(mpsc::Sender<()>),
}

pub struct ComputeTask {
    pub mlir_engine: MlirEngine,
    pub mlir_data: MlirData,
    pub unit_pos: [u32; 3],
    pub kind: ExecutionMode,
    // HANZO PATCH: None is the single-lane fast path.
    pub(crate) barrier: Option<Arc<Barrier>>,
}

impl ComputeTask {
    pub fn compute(mut self) {
        self.mlir_data.push_builtin();
        self.mlir_data.builtin.set_unit_pos(self.unit_pos);
        // HANZO PATCH: install only for this invocation on the pool thread.
        CUBE.set(self.barrier.take());
        unsafe {
            self.mlir_engine.run_kernel(&mut self.mlir_data);
        }
        CUBE.set(None);
    }
}
