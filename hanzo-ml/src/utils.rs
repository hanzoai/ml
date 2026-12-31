//! Useful functions for checking features.
use std::any::Any;
use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::Thread;

const DEFAULT_BARRIER_POOL_SPIN_LIMIT: u32 = 25_000;

/// Per-worker control on its own 64-byte cache line to prevent false sharing.
#[repr(C, align(64))]
struct Slot {
    /// `Release`-stored by parent to signal work. `Acquire-loaded by worker.
    go: AtomicUsize,
    /// `Release`-stored by worker (and its subtree) when done. `Acquire`-loaded by parent.
    done: AtomicUsize,
}

/// Closure pointer written by main before the `Release` on each root slot's `go`.
struct WorkDesc {
    trampoline: unsafe fn(*const (), usize),
    data: *const (),
}

struct BarrierPoolInner {
    slots: Box<[Slot]>,
    /// Thread handles for unpark.
    handles: OnceLock<Box<[Thread]>>,
    work: UnsafeCell<WorkDesc>,
    stop: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
}

unsafe impl Sync for BarrierPoolInner {}
unsafe impl Send for BarrierPoolInner {}

/// Two-level tree barrier pool.
///
/// Main signals one leader per CPU cluster (O(n_clusters) stores, not O(n_workers)).
/// Leaders fan work out to intra-cluster followers while main executes its own
/// slice. On-completion reduction mirrors the fan-out: followers -> leader -> main.
/// Main drains only n_cluster slots instead of n_worker slots on completion.
pub struct BarrierPool {
    inner: Box<BarrierPoolInner>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Workers that main signals directly
    root_workers: Vec<usize>,
    /// Serializes concurrent callers. Stores the current generation.
    call_lock: Mutex<usize>,
}

unsafe impl Sync for BarrierPool {}
unsafe impl Send for BarrierPool {}

thread_local! {
    static IN_BARRIER_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

unsafe fn call_trampoline<F: Fn(usize)>(data: *const (), tid: usize) {
    (*(data as *const F))(tid);
}

/// Build the two-level fan-out tree. First worker in each cluster is leader.
fn compute_tree(n_workers: usize, cluster_size: usize) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut children = vec![vec![]; n_workers];
    if n_workers == 0 || cluster_size <= 1 || cluster_size == usize::MAX {
        // Flat: every worker is a root.
        return (children, (0..n_workers).collect());
    }

    let mut roots = Vec::new();

    // First cluster: main + (cluster_size - 1) workers.
    let c0 = (cluster_size - 1).min(n_workers);
    roots.push(0);
    for f in 1..c0 {
        children[0].push(f);
    }

    // Remaining clusters: cluster_size workers each.
    let mut next = c0;
    while next < n_workers {
        let leader = next;
        roots.push(leader);
        let end = n_workers.min(next + cluster_size);
        for f in (leader + 1)..end {
            children[leader].push(f);
        }
        next = end;
    }

    (children, roots)
}

fn get_cluster_size() -> usize {
    // Later we should use `sysctlbyname("hw.perflevel0.cpusperl2")` and similar for other systems to get precise cluster size.
    // For now we use these hardcoded numbers.
    // Using `usize::MAX` simply means that the tree is flat. Every core is it's own leader.
    #[cfg(target_os = "macos")]
    return 6;
    #[cfg(not(target_os = "macos"))]
    usize::MAX
}

fn barrier_pool_spin_limit() -> u32 {
    std::env::var("BARRIER_POOL_SPIN_LIMIT")
        .ok()
        .and_then(|s| u32::from_str(&s).ok())
        .unwrap_or(DEFAULT_BARRIER_POOL_SPIN_LIMIT)
}

impl BarrierPool {
    fn new(n_workers: usize) -> Self {
        let inner = Box::new(BarrierPoolInner {
            slots: (0..n_workers)
                .map(|_| Slot {
                    go: AtomicUsize::new(0),
                    done: AtomicUsize::new(0),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            handles: OnceLock::new(),
            work: UnsafeCell::new(WorkDesc {
                trampoline: |_, _| {},
                data: std::ptr::null(),
            }),
            stop: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
        });

        let inner_ptr = &*inner as *const BarrierPoolInner as usize;
        let cluster_size = get_cluster_size();
        let (children, root_workers) = compute_tree(n_workers, cluster_size);
        let spin_limit = barrier_pool_spin_limit();

        let threads: Vec<_> = (0..n_workers)
            .map(|tid| {
                let children = children[tid].clone();
                std::thread::Builder::new()
                    .name(format!("hanzo-ml-bp-{tid}"))
                    .spawn(move || {
                        IN_BARRIER_POOL.with(|f| f.set(true));
                        set_thread_affinity();
                        let inner = unsafe { &*(inner_ptr as *const BarrierPoolInner) };
                        let slot = &inner.slots[tid];
                        let mut gen = 0usize;

                        loop {
                            // Spin briefly then park, waiting for next work item.
                            let mut spins = 0u32;
                            loop {
                                let g = slot.go.load(Ordering::Acquire);
                                if g != gen {
                                    gen = g;
                                    break;
                                }
                                if inner.stop.load(Ordering::Relaxed) {
                                    return;
                                }
                                spins += 1;
                                if spins < spin_limit {
                                    spin_loop();
                                } else {
                                    // Park deposits a token; unpark() before park() returns immediately — no race.
                                    std::thread::park();
                                    spins = 0;
                                }
                            }
                            if inner.stop.load(Ordering::Relaxed) {
                                break;
                            }

                            // Fan work out to children.
                            let handles = inner.handles.get().unwrap();
                            for &child in &children {
                                inner.slots[child].go.store(gen, Ordering::Release);
                                handles[child].unpark();
                            }

                            // Execute own work, catching panics so done is always signalled.
                            if let Err(payload) =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    let work = unsafe { &*inner.work.get() };
                                    unsafe { (work.trampoline)(work.data, tid) };
                                }))
                            {
                                let mut p = inner.panic_payload.lock().unwrap();
                                if p.is_none() {
                                    *p = Some(payload);
                                }
                            }

                            // Reduce: wait for all children before signalling parent.
                            for &child in &children {
                                while inner.slots[child].done.load(Ordering::Acquire) != gen {
                                    spin_loop();
                                }
                            }

                            // Signal done unconditionally so main/parent never deadlocks.
                            slot.done.store(gen, Ordering::Release);
                        }
                    })
                    .expect("failed to spawn hanzo barrier pool worker")
            })
            .collect();

        inner
            .handles
            .set(
                threads
                    .iter()
                    .map(|jh| jh.thread().clone())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
            .ok();
        BarrierPool {
            inner,
            threads,
            root_workers,
            call_lock: Mutex::new(0),
        }
    }

    #[inline]
    pub fn n_workers(&self) -> usize {
        self.threads.len()
    }
}

/// RAII guard that blocks until all root workers have finished.
struct BarrierGuard<'a> {
    inner: &'a BarrierPoolInner,
    roots: &'a [usize],
    gen: usize,
}

impl Drop for BarrierGuard<'_> {
    fn drop(&mut self) {
        for &root in self.roots {
            while self.inner.slots[root].done.load(Ordering::Acquire) != self.gen {
                spin_loop();
            }
        }
        // Always clear any stored panic. Propagate unless main is not already unwinding.
        let payload = self.inner.panic_payload.lock().unwrap().take();
        if !std::thread::panicking() {
            if let Some(p) = payload {
                std::panic::resume_unwind(p);
            }
        }
    }
}

impl BarrierPool {
    /// Calls `f(tid)` exactly once for every `tid` in `0..=n_workers()`, each on its own
    /// thread (the caller and the pool's workers), and returns when all calls are done.
    ///
    /// A call made from inside a callback (on a worker or on the submitting thread) runs
    /// all of its calls inline on that thread, one after the other. So calls of `f` must not
    /// wait for one another (barrier, channel, flag): nested, such a wait never returns.
    pub fn execute<F: Fn(usize) + Sync>(&self, f: F) {
        let n = self.threads.len();
        if n == 0 {
            f(0);
            return;
        }
        if IN_BARRIER_POOL.with(|flag| flag.get()) {
            (0..=n).for_each(f);
            return;
        }

        // The lock only guards the generation counter, which stays valid when a callback
        // panics, so a poisoned lock is taken as is.
        let mut guard = self
            .call_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let new_gen = guard.wrapping_add(1);
        *guard = new_gen;

        unsafe {
            let work = &mut *self.inner.work.get();
            work.trampoline = call_trampoline::<F>;
            work.data = &f as *const F as *const ();
        }

        let handles = self.inner.handles.get().unwrap();
        for &root in &self.root_workers {
            self.inner.slots[root].go.store(new_gen, Ordering::Release);
            handles[root].unpark();
        }

        // Guard waits for workers and propagates panics on drop.
        let _guard = BarrierGuard {
            inner: &self.inner,
            roots: &self.root_workers,
            gen: new_gen,
        };

        // Main thread participates as worker n (workers are 0..n-1). Like the workers it
        // is marked as inside the pool for the callback, so a nested call runs inline
        // instead of waiting for `call_lock`. The marker is cleared on unwind too.
        struct Inside;
        impl Drop for Inside {
            fn drop(&mut self) {
                IN_BARRIER_POOL.with(|flag| flag.set(false));
            }
        }
        IN_BARRIER_POOL.with(|flag| flag.set(true));
        let inside = Inside;
        f(n);
        drop(inside);
        // _guard drops here, waiting for root workers.
    }

    // Static per-tid slices make every op wait for the slowest thread; a shared cursor
    // lets fast threads absorb a straggler's work instead of spinning at the barrier.
    pub(crate) fn execute_static<F: Fn(std::ops::Range<usize>) + Sync>(
        &self,
        n_items: usize,
        f: F,
    ) {
        if n_items == 0 {
            return;
        }
        if n_items == 1 || IN_BARRIER_POOL.with(|f| f.get()) {
            f(0..n_items);
            return;
        }
        let chunk = n_items.div_ceil(self.threads.len() + 1);
        self.execute(|tid| {
            let start = tid * chunk;
            if start < n_items {
                f(start..n_items.min(start + chunk));
            }
        });
    }

    pub fn execute_chunked<F: Fn(std::ops::Range<usize>) + Sync>(&self, n_items: usize, f: F) {
        if n_items == 0 {
            return;
        }
        // Single-item work and nested use from a worker run inline to avoid waking the pool
        // (and to prevent deadlock on `call_lock` when nested).
        if n_items == 1 || IN_BARRIER_POOL.with(|f| f.get()) {
            f(0..n_items);
            return;
        }
        let n_threads = self.threads.len() + 1;
        // ~8 grabs per thread amortizes cursor contention while keeping tail imbalance small
        let chunk = n_items.div_ceil(n_threads * 8).max(1);
        let cursor = AtomicUsize::new(0);
        self.execute(|_| loop {
            let start = cursor.fetch_add(chunk, Ordering::Relaxed);
            if start >= n_items {
                break;
            }
            f(start..n_items.min(start + chunk));
        });
    }
}

impl Drop for BarrierPool {
    fn drop(&mut self) {
        if self.threads.is_empty() {
            return;
        }
        self.inner.stop.store(true, Ordering::Relaxed);
        let new_gen = self
            .call_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .wrapping_add(1);
        let handles = self.inner.handles.get();
        // Signal ALL slots and unpark them so parked workers wake immediately.
        for (i, slot) in self.inner.slots.iter().enumerate() {
            slot.go.store(new_gen, Ordering::Release);
            if let Some(hs) = handles {
                hs[i].unpark();
            }
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

static BARRIER_POOL: OnceLock<BarrierPool> = OnceLock::new();

/// Persistent barrier pool
pub fn barrier_pool() -> &'static BarrierPool {
    BARRIER_POOL.get_or_init(|| BarrierPool::new(hanzo_num_threads().saturating_sub(1)))
}

pub fn with_threadpool<F: FnOnce() -> R + Send, R: Send>(f: F) -> R {
    hanzo_pool().install(f)
}

pub fn init_global_threadpool() {
    set_thread_affinity();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(get_num_threads())
        .start_handler(|_| set_thread_affinity())
        .build_global();
}

/// Detected once: counting physical cores reads /proc/cpuinfo on Linux, and this is asked
/// for on every matmul.
fn default_num_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(detect_num_threads)
}

fn detect_num_threads() -> usize {
    let physical = {
        #[cfg(target_os = "macos")]
        {
            perf_core_count().unwrap_or_else(num_cpus::get_physical)
        }
        #[cfg(target_os = "linux")]
        {
            linux_env_cpu_mask()
                .or_else(linux_preferred_cpus)
                .map(<[_]>::len)
                .unwrap_or_else(num_cpus::get_physical)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            num_cpus::get_physical()
        }
    };
    physical.max(1) // safeguard against bad number
}

fn rayon_num_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| usize::from_str(&s).ok())
        .filter(|nt| nt > &0)
        .unwrap_or_else(default_num_threads)
}

fn hanzo_num_threads() -> usize {
    std::env::var("NUM_THREADS")
        .ok()
        .and_then(|s| usize::from_str(&s).ok())
        .filter(|nt| nt > &0)
        .unwrap_or_else(rayon_num_threads)
}

pub fn get_num_threads() -> usize {
    // Respond to the same environment variable as rayon.
    rayon_num_threads()
}

/// On Apple Silicon: P-core count via `hw.perflevel0.logicalcpu`.
/// Returns None on Intel Macs (key absent) or on error.
#[cfg(target_os = "macos")]
fn perf_core_count() -> Option<usize> {
    use std::os::raw::c_void;
    let mut count: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    let ret = unsafe {
        libc::sysctlbyname(
            c"hw.perflevel0.logicalcpu".as_ptr().cast(),
            &mut count as *mut u32 as *mut c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (ret == 0 && count > 0).then_some(count as usize)
}

#[cfg(target_os = "linux")]
fn linux_preferred_cpus() -> Option<&'static [usize]> {
    static CPUS: OnceLock<Option<Vec<usize>>> = OnceLock::new();
    CPUS.get_or_init(linux_detect_preferred_cpus).as_deref()
}

#[cfg(target_os = "linux")]
fn linux_env_cpu_mask() -> Option<&'static [usize]> {
    static CPUS: OnceLock<Option<Vec<usize>>> = OnceLock::new();
    CPUS.get_or_init(|| {
        std::env::var("CPU_MASK")
            .ok()
            .and_then(|mask| linux_parse_cpu_list(&mask))
    })
    .as_deref()
}

#[cfg(target_os = "linux")]
fn linux_affinity_enabled() -> bool {
    std::env::var("CPU_AFFINITY")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
fn linux_affinity_cpus() -> Option<&'static [usize]> {
    linux_env_cpu_mask().or_else(|| {
        linux_affinity_enabled()
            .then(linux_preferred_cpus)
            .flatten()
    })
}

#[cfg(target_os = "linux")]
fn linux_parse_cpu_list(mask: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in mask
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let (start, end) = if let Some((start, end)) = part.split_once('-') {
            let start = start.trim().parse::<usize>().ok()?;
            let end = end.trim().parse::<usize>().ok()?;
            (start, end)
        } else {
            let cpu = part.parse::<usize>().ok()?;
            (cpu, cpu)
        };
        if start > end {
            return None;
        }
        cpus.extend(start..=end);
    }
    cpus.sort_unstable();
    cpus.dedup();
    (!cpus.is_empty()).then_some(cpus)
}

/// Select big/performance CPU indices from `(cpu_idx, capacity)` pairs.
///
/// Uses a 70% peak-capacity threshold so 3-cluster Armv9.2 SoCs (e.g. CIX Sky1:
/// 4x A720 @ 1024 + 4x A720 @ ~850 + 4x A520 @ ~450) retain all big cores while
/// excluding little/efficiency cores. Returns `None` on homogeneous topologies.
#[cfg(any(target_os = "linux", test))]
fn select_preferred_cpus(cpus: &[(usize, usize)]) -> Option<Vec<usize>> {
    if cpus.len() < 2 {
        return None;
    }
    let min = cpus.iter().map(|&(_, cap)| cap).min()?;
    let max = cpus.iter().map(|&(_, cap)| cap).max()?;
    if max == 0 || min * 10 >= max * 7 {
        return None;
    }
    let total_cpus = cpus.len();
    let mut preferred = cpus
        .iter()
        .filter(|&&(_, cap)| cap * 10 >= max * 7)
        .map(|&(idx, _)| idx)
        .collect::<Vec<_>>();
    preferred.sort_unstable();
    (!preferred.is_empty() && preferred.len() < total_cpus).then_some(preferred)
}

#[cfg(target_os = "linux")]
fn linux_detect_preferred_cpus() -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let cpu_name = entry.file_name();
        let cpu_name = cpu_name.to_str()?;
        let Some(idx) = cpu_name
            .strip_prefix("cpu")
            .and_then(|idx| idx.parse::<usize>().ok())
        else {
            continue;
        };
        let path = entry.path();
        let capacity = std::fs::read_to_string(path.join("cpu_capacity"))
            .ok()?
            .trim()
            .parse::<usize>()
            .ok()?;
        cpus.push((idx, capacity));
    }
    select_preferred_cpus(&cpus)
}

static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

pub(crate) fn hanzo_pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(get_num_threads())
            .start_handler(|_| set_thread_affinity())
            .build()
            .expect("failed to build hanzo rayon threadpool")
    })
}

#[cfg(target_os = "macos")]
/// Elevate the thread QoS so macOS prefers running on Performance (P) cores.
pub fn set_thread_affinity() {
    use libc::{pthread_set_qos_class_self_np, qos_class_t::QOS_CLASS_USER_INTERACTIVE};
    unsafe {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline(always)]
pub fn set_thread_affinity() {
    #[cfg(target_os = "linux")]
    if let Some(cpus) = linux_affinity_cpus() {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for &cpu in cpus {
                libc::CPU_SET(cpu, &mut set);
            }
            let _ = libc::pthread_setaffinity_np(
                libc::pthread_self(),
                std::mem::size_of::<libc::cpu_set_t>(),
                &set,
            );
        }
    }
}

pub fn has_accelerate() -> bool {
    cfg!(feature = "accelerate")
}

pub fn has_mkl() -> bool {
    cfg!(feature = "mkl")
}

pub fn cuda_is_available() -> bool {
    cfg!(feature = "cuda")
}

pub fn metal_is_available() -> bool {
    cfg!(feature = "metal")
}

pub fn with_avx() -> bool {
    crate::cpu::features::get().avx2
}

pub fn with_neon() -> bool {
    crate::cpu::features::get().neon
}

pub fn with_simd128() -> bool {
    cfg!(target_feature = "simd128")
}

pub fn with_f16c() -> bool {
    crate::cpu::features::get().f16c
}

// Read canonical `ML_*` env var first; fall back to `legacy_hanzo_name` only when `ML_*` is unset.
pub fn ml_env_var(ml_name: &str, legacy_hanzo_name: &str) -> Result<String, std::env::VarError> {
    match std::env::var(ml_name) {
        Err(std::env::VarError::NotPresent) => std::env::var(legacy_hanzo_name),
        res => res,
    }
}

// Read canonical `ML_*` OsString env var first; fall back to `legacy_hanzo_name` only when `ML_*` is unset.
pub fn ml_env_os(ml_name: &str, legacy_hanzo_name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(ml_name).or_else(|| std::env::var_os(legacy_hanzo_name))
}

#[cfg(test)]
mod env_tests {
    use super::{ml_env_os, ml_env_var};
    use std::sync::Mutex;

    static LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn ml_prefix_takes_precedence_over_legacy_hanzo() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ml_k = "ML_TEST_ENV_PRECEDENCE";
        let hz_k = "HANZO_TEST_ENV_PRECEDENCE";
        unsafe {
            std::env::remove_var(ml_k);
            std::env::remove_var(hz_k);
        }
        assert_eq!(ml_env_var(ml_k, hz_k), Err(std::env::VarError::NotPresent));
        assert_eq!(ml_env_os(ml_k, hz_k), None);

        unsafe {
            std::env::set_var(hz_k, "legacy");
        }
        assert_eq!(ml_env_var(ml_k, hz_k).as_deref(), Ok("legacy"));

        unsafe {
            std::env::set_var(ml_k, "dsl");
        }
        assert_eq!(ml_env_var(ml_k, hz_k).as_deref(), Ok("dsl"));
        assert_eq!(
            ml_env_os(ml_k, hz_k)
                .and_then(|v| v.into_string().ok())
                .as_deref(),
            Some("dsl")
        );

        unsafe {
            std::env::remove_var(ml_k);
            std::env::remove_var(hz_k);
        }
    }
}

#[cfg(test)]
mod cpu_topology_tests {
    use super::select_preferred_cpus;

    #[test]
    fn prefers_all_big_clusters_on_three_cluster_arm64() {
        // CIX Sky1-style 4x A720 high + 4x A720 mid + 4x A520 little
        let sky1: Vec<(usize, usize)> = vec![
            (0, 450),
            (1, 450),
            (2, 450),
            (3, 450),
            (4, 860),
            (5, 860),
            (6, 860),
            (7, 860),
            (8, 1024),
            (9, 1024),
            (10, 1024),
            (11, 1024),
        ];
        assert_eq!(select_preferred_cpus(&sky1), Some(vec![4, 5, 6, 7, 8, 9, 10, 11]));

        // 2-cluster 4+4 big.LITTLE
        let two_cluster: Vec<(usize, usize)> = vec![
            (0, 420),
            (1, 420),
            (2, 420),
            (3, 420),
            (4, 1024),
            (5, 1024),
            (6, 1024),
            (7, 1024),
        ];
        assert_eq!(select_preferred_cpus(&two_cluster), Some(vec![4, 5, 6, 7]));

        // Homogeneous
        let homo: Vec<(usize, usize)> = (0..8).map(|i| (i, 1024)).collect();
        assert_eq!(select_preferred_cpus(&homo), None);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::linux_parse_cpu_list;

    #[test]
    fn parses_cpu_list() {
        assert_eq!(
            linux_parse_cpu_list("5-9,15,17-19"),
            Some(vec![5, 6, 7, 8, 9, 15, 17, 18, 19])
        );
        assert_eq!(linux_parse_cpu_list(" 3 , 1-2,2 "), Some(vec![1, 2, 3]));
    }

    #[test]
    fn rejects_invalid_cpu_list() {
        assert_eq!(linux_parse_cpu_list(""), None);
        assert_eq!(linux_parse_cpu_list("9-5"), None);
        assert_eq!(linux_parse_cpu_list("5,a"), None);
    }
}

#[cfg(test)]
mod barrier_pool_tests {
    use super::BarrierPool;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    fn small_rayon_pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    #[test]
    fn execute_keeps_its_own_threads_on_a_rayon_pool() {
        let pool = BarrierPool::new(3);
        // Every call must be running before any may finish, which needs four threads. The
        // rayon pool has one.
        let all_started = Barrier::new(4);
        let calls = AtomicUsize::new(0);
        small_rayon_pool(1).install(|| {
            pool.execute(|_| {
                all_started.wait();
                calls.fetch_add(1, Ordering::Relaxed);
            })
        });
        assert_eq!(calls.into_inner(), 4);
    }

    /// Runs `body` on its own thread and fails if it has not finished after ten seconds.
    fn finishes<R: Send + 'static>(body: impl FnOnce() -> R + Send + 'static) -> R {
        let (done, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || done.send(body()));
        result
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("nested barrier pool call did not finish")
    }

    #[test]
    fn nested_calls_run_inline_on_every_thread() {
        let pool = std::sync::Arc::new(BarrierPool::new(3));
        // Every callback, the submitting thread's included, makes a nested call.
        let chunked = {
            let pool = pool.clone();
            finishes(move || {
                let items = AtomicUsize::new(0);
                pool.execute(|_| {
                    pool.execute_chunked(64, |range| {
                        items.fetch_add(range.len(), Ordering::Relaxed);
                    })
                });
                items.into_inner()
            })
        };
        assert_eq!(chunked, 4 * 64);
        let direct = {
            let pool = pool.clone();
            finishes(move || {
                let calls = AtomicUsize::new(0);
                pool.execute(|_| {
                    pool.execute(|_| {
                        calls.fetch_add(1, Ordering::Relaxed);
                    })
                });
                calls.into_inner()
            })
        };
        assert_eq!(direct, 4 * 4);
        // The submitting thread is outside the pool again afterwards.
        let again = finishes(move || {
            let threads = std::sync::Mutex::new(std::collections::HashSet::new());
            pool.execute(|_| {
                threads.lock().unwrap().insert(std::thread::current().id());
            });
            threads.into_inner().unwrap().len()
        });
        assert_eq!(again, 4);
    }

    #[test]
    fn the_submitting_thread_leaves_the_pool_after_a_panic() {
        use super::IN_BARRIER_POOL;
        let pool = std::sync::Arc::new(BarrierPool::new(1));
        let still_inside = finishes(move || {
            let caller = std::thread::current().id();
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.execute(|_| {
                    if std::thread::current().id() == caller {
                        panic!("callback failed");
                    }
                })
            }));
            assert!(panicked.is_err());
            // The pool still works, and still uses both of its threads.
            let threads = std::sync::Mutex::new(std::collections::HashSet::new());
            pool.execute(|_| {
                threads.lock().unwrap().insert(std::thread::current().id());
            });
            assert_eq!(threads.into_inner().unwrap().len(), 2);
            IN_BARRIER_POOL.with(|flag| flag.get())
        });
        assert!(!still_inside);
    }

    #[test]
    fn execute_does_not_run_other_rayon_jobs_on_the_caller() {
        use std::cell::Cell;
        thread_local! {
            static BUSY: Cell<bool> = const { Cell::new(false) };
        }
        let pool = BarrierPool::new(2);
        let reentered = AtomicUsize::new(0);
        // More queued jobs than rayon threads: a job that ran on a thread inside another
        // job's `execute` would see that thread's flag still set.
        small_rayon_pool(2).install(|| {
            rayon::scope(|scope| {
                for _ in 0..16 {
                    scope.spawn(|_| {
                        if BUSY.with(|busy| busy.replace(true)) {
                            reentered.fetch_add(1, Ordering::Relaxed);
                        }
                        pool.execute(|_| std::thread::yield_now());
                        BUSY.with(|busy| busy.set(false));
                    });
                }
            })
        });
        assert_eq!(reentered.into_inner(), 0);
    }
}
