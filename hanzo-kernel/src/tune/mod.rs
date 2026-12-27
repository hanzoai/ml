//! Autotune: **one source per op, the schedule picked per device.**
//!
//! The "collapse" program. A backend used to fork a kernel per device to hand-tune the schedule
//! (tile size, vector width, unroll factor, cube dim). The DSL already gives ONE source lowered to
//! every backend; autotune closes the loop on the schedule: expose the schedule as `#[comptime]`
//! knobs on that one source, prune infeasible schedules using [`crate::discovery::HwDiscovery`],
//! time only the physics-feasible survivors once per `(hw_fp, op, shape-class)`, and persist the
//! winner in the XDG TSV cache. Any hardware, driver, or kernel-revision change yields a new
//! `hw_fp` and auto-invalidates cleanly — zero timers, zero watchers, zero polling.

mod cache;
mod evo;
mod schedules;
#[cfg(test)]
mod tests;

pub use cache::{device_id, global, xdg_cache_dir, Pick, Tuned, Tuner, Variant};
pub use evo::{Config, Evaluator, EvoReport, Evolution, Evolved, Param, Rng, Space, Verdict};
pub use schedules::{ScheduleCandidate, ScheduleFamily, ScheduleSpace, ShapeClass};
