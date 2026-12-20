# Hanzo patches to cubecl-cpu 0.10.0

The standalone `hanzo-kernel` workspace uses this copy for CPU validation. The source came from the crates.io archive with SHA-256 `f572143f54e42a49ee0635a4ec36005f639e62be029e4f49890c808985981b35`, upstream revision `7cf203735e095e640a2c03b2400d0faa03196bb4`. Both upstream license files are included. Compare the two source trees with `diff -ru` to review the changes marked `HANZO PATCH`.

## Worker synchronisation

The original runtime used process-wide counters and a spin loop for each barrier. An emulated workgroup can have many more lanes than a host has physical cores. A waiting lane could spend its entire time slice spinning while another lane was still waiting to run.

In `src/compute/runner.rs`, each dispatch creates a single reusable `std::sync::Barrier` for its worker cohort. A single lane needs no allocation. In `src/compute/compute_task.rs`, each worker installs its shared handle in thread-local storage for the duration of the JIT call. The existing no-argument callback now waits on that barrier. The worker clears the handle before taking another task. Unrelated dispatches cannot change the participant count or release one another's waiters.

The runtime still creates one worker thread per emulated lane. As before, a kernel must have all lanes reach each barrier in the same order. This patch changes host scheduling only. GPU programs and numeric thresholds are unchanged. Cargo applies this patch at the standalone workspace root. A downstream crate needs its own root patch to opt into this CPU runtime.

## Validation

Run these commands from `hanzo-kernel` after resolving dependencies.

```sh
cargo test --locked --no-default-features --features cpu --test cpu_barrier
cargo test --locked --no-default-features --features cpu -- --test-threads=1
```

The first test rotates values across lanes using two barriers per round. It reuses workers across several dispatches, including a single lane, an odd width, and groups of 128. The second exercises the library, binaries, integration test and doctests. Retire the patch when the upstream release passes these checks on an oversubscribed host.
