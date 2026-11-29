//! `hanzo-train` — training on hanzo-ml.
//!
//! - [`cluster`]: one model trained across heterogeneous machines (Metal, CUDA, ROCm, CPU) by
//!   local SGD with an outer Nesterov step (DiLoCo): a coordinator, workers that join at any
//!   time, bf16 deltas with error feedback, requeue on drop, checkpoints that resume bit for bit,
//!   and [`cluster::adacheck`] content-addressed checkpoint deduplication (HIP-1349).
//!   A model plugs in behind [`cluster::Model`].
//! - [`adam`]: AdamW with a learning rate per parameter and its state in the open.
//! - [`gpu`]: a floor on free memory, and GPU utilization on macOS.
//! - [`model`], [`cache`], [`dspark`]: the DSpark speculative-draft model, the target cache it
//!   trains on, and the two on the cluster runtime; the `hanzo-train` binary (`fit`, `join`)
//!   trains it and writes a checkpoint in the exact layout the engine's `qwen3_dspark.rs` loader
//!   expects.
//! - [`raft`]: Retrieval-Aware Fine-Tuning (HIP-1346) with SPDX license and tenant isolation gates.
//! - [`agent_lightning`]: Coding-agent trajectory training (HIP-1348) with reward-hacking
//!   screening and credential/PII scrubbing.

pub mod adam;
pub mod agent_lightning;
pub mod cache;
pub mod cluster;
pub mod dspark;
pub mod gpu;
pub mod model;
pub mod raft;

pub use cache::Cache;
pub use model::{markov_bias, verify_checkpoint, Dspark, DsparkCfg};
