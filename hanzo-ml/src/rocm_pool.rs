//! Bounded total-byte LRU device-memory pool for the ROCm backend.
//!
//! Kept free of `rocm-rs` / HIP FFI imports so the eviction logic, invariants,
//! and env-var configuration are compiled and unit-tested on every platform.

#![cfg_attr(not(feature = "rocm"), allow(dead_code))]

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;

/// Maximum idle buffers retained in any single size class.
pub const MAX_POOLED_PER_SIZE: usize = 64;

/// Default total idle-byte cap across all size classes (`4096` MiB = 4 GiB).
///
/// Overridable via `ML_ROCM_POOL_MAX_MB` or `HANZO_ROCM_POOL_MAX_MB` (`0`
/// disables caching so every dropped buffer is returned to `hipFree` at once).
pub const DEFAULT_POOL_MAX_BYTES: usize = 4096 << 20;

/// Bytes the pool keeps once a caller says a burst of work is done
/// ([`PoolInner::trim`]): enough for decode's small, repeating buffers while
/// returning large prefill temporaries to the driver.
pub const POOL_IDLE_BYTES: usize = 1 << 30;

/// Read the pool's total-byte cap from `ML_ROCM_POOL_MAX_MB` / `HANZO_ROCM_POOL_MAX_MB`.
///
/// Returns [`DEFAULT_POOL_MAX_BYTES`] when unset or unparseable, and `0` when
/// explicitly set to `"0"` (disables caching).
pub fn pool_max_bytes_from_env() -> usize {
    parse_max_mb(
        crate::utils::ml_env_var("ML_ROCM_POOL_MAX_MB", "HANZO_ROCM_POOL_MAX_MB")
            .ok()
            .as_deref(),
    )
}

fn parse_max_mb(val: Option<&str>) -> usize {
    match val.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(mb) => mb.saturating_mul(1 << 20),
        None => DEFAULT_POOL_MAX_BYTES,
    }
}

/// The bytes allocated for a request of `size` bytes: exact up to 1 MiB, where
/// decode's buffers repeat exactly, then rounded up to an eighth of the power
/// of two below. Buffers whose size drifts from one call to the next (a chunked
/// prefill's growing context, prompts of different lengths) then share a class
/// and are reused instead of each leaving a buffer behind.
pub fn class_bytes(size: usize) -> usize {
    const EXACT: usize = 1 << 20;
    if size <= EXACT {
        return size;
    }
    let step = (1usize << (usize::BITS - 1 - size.leading_zeros())) / 8;
    size.div_ceil(step) * step
}

/// Caching device-memory pool: byte-size -> free device pointers (as usize),
/// bounded total-byte LRU eviction, and a hipGraph-capture reservation depth.
///
/// Reusing freed buffers avoids per-op `hipMalloc`, which is a *synchronizing*
/// call on HIP — it blocks the CPU until all pending GPU work completes. Without
/// pooling, every tensor op (each allocates its output) silently serializes the
/// stream, so the GPU sits ~95% idle waiting on the CPU: the WSL-bridge ~1 tok/s
/// killer. Buffers are returned to the pool on Drop instead of being freed, and
/// bounded by `max_cached_bytes` with exact global LRU eviction so varying
/// prefill chunk sizes never leak GTT RAM or trigger OOM.
///
/// # Complexity & invariants
///
/// - `free[capacity]` stores idle `(ptr, tick)` pairs in strictly increasing
///   `tick` order (front = oldest, back = most recently released).
/// - `lru[tick]` mirrors the exact bijection `(capacity, ptr)` for every idle
///   buffer in `free`.
/// - `acquire(capacity)` pops from the back of `free[capacity]` (MRU within
///   size class) and removes its tick from `lru` — `O(log N)`.
/// - `release(capacity, ptr, ...)` evicts global oldest entries via
///   `lru.pop_first()` + `free[evict_cap].pop_front()` until
///   `total_cached_bytes + capacity <= max_cached_bytes` — amortized `O(log N)`.
/// - Evicted pointers are returned to the caller so `hipFree` runs outside the
///   pool `Mutex`.
///
/// # hipGraph captures
///
/// A captured decode forward bakes the *device pointer* of every output buffer
/// into the graph's kernel nodes. After capture those buffers are normally
/// dropped back into the freelist and handed out to later eager allocations —
/// but the graph still writes to / reads from those exact pointers on every
/// replay. A buffer allocated during a capture therefore carries that capture's
/// id, and one dropped while the capture's graph still exists is parked instead
/// of recycled. [`PoolInner::retire`] ends the graph's claim: what it parked
/// returns to the pool, and what is still held returns on its own Drop.
pub struct PoolInner {
    /// capacity in bytes -> idle `(ptr, tick)` pairs ordered oldest..newest.
    free: HashMap<usize, VecDeque<(usize, u64)>>,
    /// Global LRU index: monotonic release `tick` -> `(capacity, ptr)`.
    lru: BTreeMap<u64, (usize, usize)>,
    /// Next strictly-increasing LRU tick.
    next_tick: u64,
    /// Total bytes held idle in `free`, always `<= max_cached_bytes`.
    total_cached_bytes: usize,
    /// Hard cap on `total_cached_bytes` (`0` disables caching).
    max_cached_bytes: usize,
    /// Captures in flight, innermost last.
    capturing: Vec<u64>,
    /// Next capture id.
    next_capture: u64,
    /// Capture id -> `(capacity, ptr)` dropped since. A capture has an entry for
    /// as long as its graph can be replayed.
    parked: HashMap<u64, Vec<(usize, usize)>>,
}

impl Default for PoolInner {
    fn default() -> Self {
        Self::with_max_bytes(pool_max_bytes_from_env())
    }
}

impl PoolInner {
    /// Construct a pool with an explicit total-byte cap (`0` disables caching).
    pub fn with_max_bytes(max_cached_bytes: usize) -> Self {
        Self {
            free: HashMap::new(),
            lru: BTreeMap::new(),
            next_tick: 0,
            total_cached_bytes: 0,
            max_cached_bytes,
            capturing: Vec::new(),
            next_capture: 0,
            parked: HashMap::new(),
        }
    }

    /// Configured total idle-byte cap (`0` = caching disabled).
    pub fn max_cached_bytes(&self) -> usize {
        self.max_cached_bytes
    }

    /// Bytes currently held idle in the pool.
    #[allow(dead_code)]
    pub fn total_cached_bytes(&self) -> usize {
        self.total_cached_bytes
    }

    /// True while a hipGraph capture scope is open on this pool.
    pub fn is_capturing(&self) -> bool {
        !self.capturing.is_empty()
    }

    /// The innermost capture in flight: the one a buffer allocated now belongs to.
    pub fn capture(&self) -> Option<u64> {
        self.capturing.last().copied()
    }

    /// Start a capture. Its buffers stay out of the freelist until [`Self::retire`].
    pub fn begin_capture(&mut self) -> u64 {
        let id = self.next_capture;
        self.next_capture += 1;
        self.capturing.push(id);
        self.parked.insert(id, Vec::new());
        id
    }

    /// Stop recording: buffers allocated from here on do not belong to capture `id`.
    pub fn end_capture(&mut self, id: u64) {
        self.capturing.retain(|&c| c != id);
    }

    /// Capture `id` has no graph any more: recycle what it parked. The caller
    /// frees what comes back outside the lock.
    pub fn retire(&mut self, id: u64) -> Vec<usize> {
        self.end_capture(id);
        let mut out = Vec::new();
        for (capacity, ptr) in self.parked.remove(&id).unwrap_or_default() {
            out.append(&mut self.release(capacity, ptr, None));
        }
        out
    }

    /// Bytes parked for graphs that can still be replayed.
    pub fn parked_bytes(&self) -> usize {
        self.parked.values().flatten().map(|&(cap, _)| cap).sum()
    }

    /// Pop the most recently released idle buffer of exact `capacity`, if any.
    pub fn acquire(&mut self, capacity: usize) -> Option<usize> {
        let (ptr, tick) = match self.free.entry(capacity) {
            Entry::Occupied(mut e) => {
                let item = e.get_mut().pop_back();
                if e.get().is_empty() {
                    e.remove();
                }
                item?
            }
            Entry::Vacant(_) => return None,
        };
        let removed = self.lru.remove(&tick);
        debug_assert_eq!(removed, Some((capacity, ptr)));
        self.total_cached_bytes -= capacity;
        Some(ptr)
    }

    /// Return `ptr` (of size `capacity`) to the pool, returning any pointers
    /// that must be freed by the caller outside the lock (in LRU eviction order).
    ///
    /// - A pointer allocated in `capture` is parked while that capture's graph exists.
    /// - When `max_cached_bytes == 0` or `capacity > max_cached_bytes`, `ptr` is
    ///   returned immediately for `hipFree` without evicting smaller hot buffers.
    /// - Otherwise, the oldest entries are evicted until `total_cached_bytes + capacity
    ///   <= max_cached_bytes` (and per-size count stays within [`MAX_POOLED_PER_SIZE`]).
    pub fn release(&mut self, capacity: usize, ptr: usize, capture: Option<u64>) -> Vec<usize> {
        if ptr == 0 {
            return Vec::new();
        }
        if let Some(parked) = capture.and_then(|id| self.parked.get_mut(&id)) {
            parked.push((capacity, ptr));
            return Vec::new();
        }
        if capacity == 0 || self.max_cached_bytes == 0 || capacity > self.max_cached_bytes {
            return vec![ptr];
        }

        let mut evicted = Vec::new();

        // Enforce per-size-class cap by evicting the oldest idle buffer in this class.
        if let Entry::Occupied(mut e) = self.free.entry(capacity) {
            if e.get().len() >= MAX_POOLED_PER_SIZE {
                if let Some((old_ptr, old_tick)) = e.get_mut().pop_front() {
                    let removed = self.lru.remove(&old_tick);
                    debug_assert_eq!(removed, Some((capacity, old_ptr)));
                    self.total_cached_bytes -= capacity;
                    evicted.push(old_ptr);
                }
                if e.get().is_empty() {
                    e.remove();
                }
            }
        }

        // Evict globally least-recently-used idle buffers until the new buffer fits.
        let limit = self.max_cached_bytes - capacity;
        while self.total_cached_bytes > limit {
            let Some((evict_tick, (evict_cap, evict_ptr))) = self.lru.pop_first() else {
                break;
            };
            if let Entry::Occupied(mut e) = self.free.entry(evict_cap) {
                let popped = e.get_mut().pop_front();
                debug_assert_eq!(popped, Some((evict_ptr, evict_tick)));
                if e.get().is_empty() {
                    e.remove();
                }
            }
            self.total_cached_bytes -= evict_cap;
            evicted.push(evict_ptr);
        }

        let tick = self.next_tick;
        self.next_tick += 1;
        self.free
            .entry(capacity)
            .or_default()
            .push_back((ptr, tick));
        self.lru.insert(tick, (capacity, ptr));
        self.total_cached_bytes += capacity;

        evicted
    }

    /// Take buffers out of the pool, largest class first (oldest first within
    /// each class), until it holds at most `keep` bytes. The caller frees what
    /// comes back outside the lock: `hipFree` synchronizes.
    pub fn trim(&mut self, keep: usize) -> Vec<usize> {
        if self.total_cached_bytes <= keep {
            return Vec::new();
        }
        let mut classes: Vec<usize> = self.free.keys().copied().collect();
        classes.sort_unstable_by(|a, b| b.cmp(a));
        let mut out = Vec::new();
        for class in classes {
            while self.total_cached_bytes > keep {
                let Some((ptr, tick)) = self.free.get_mut(&class).and_then(VecDeque::pop_front)
                else {
                    break;
                };
                let removed = self.lru.remove(&tick);
                debug_assert_eq!(removed, Some((class, ptr)));
                self.total_cached_bytes -= class;
                out.push(ptr);
            }
        }
        self.free.retain(|_, v| !v.is_empty());
        out
    }
}

/// Release `ptr` back to `pool` and invoke `free_fn` on every evicted (or
/// immediately rejected) pointer AFTER releasing the pool `Mutex`.
pub fn release_with<F: FnMut(usize)>(
    pool: &Mutex<PoolInner>,
    capacity: usize,
    ptr: usize,
    capture: Option<u64>,
    mut free_fn: F,
) {
    let to_free = match pool.lock() {
        Ok(mut inner) => inner.release(capacity, ptr, capture),
        Err(_) => {
            if ptr != 0 {
                free_fn(ptr);
            }
            return;
        }
    };
    for evicted in to_free {
        free_fn(evicted);
    }
}

/// Retire capture `id` and invoke `free_fn` on every pointer the pool has no
/// room for AFTER releasing the pool `Mutex`.
pub fn retire_with<F: FnMut(usize)>(pool: &Mutex<PoolInner>, id: u64, mut free_fn: F) {
    let freed = pool
        .lock()
        .map(|mut inner| inner.retire(id))
        .unwrap_or_default();
    for ptr in freed {
        free_fn(ptr);
    }
}

/// Trim `pool` down to at most `keep` cached bytes and invoke `free_fn` on
/// every reclaimed pointer AFTER releasing the pool `Mutex`.
pub fn trim_with<F: FnMut(usize)>(pool: &Mutex<PoolInner>, keep: usize, mut free_fn: F) {
    let freed = pool
        .lock()
        .map(|mut inner| inner.trim(keep))
        .unwrap_or_default();
    for ptr in freed {
        free_fn(ptr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invariants(pool: &PoolInner) {
        assert!(
            pool.total_cached_bytes <= pool.max_cached_bytes,
            "total_cached_bytes ({}) exceeded max_cached_bytes ({})",
            pool.total_cached_bytes,
            pool.max_cached_bytes
        );
        let mut sum_bytes = 0usize;
        let mut sum_count = 0usize;
        for (&cap, bucket) in &pool.free {
            assert!(!bucket.is_empty(), "empty bucket left in free map");
            assert!(bucket.len() <= MAX_POOLED_PER_SIZE);
            let mut prev_tick = None;
            for &(ptr, tick) in bucket {
                if let Some(prev) = prev_tick {
                    assert!(tick > prev, "bucket ticks not strictly increasing");
                }
                prev_tick = Some(tick);
                assert_eq!(pool.lru.get(&tick), Some(&(cap, ptr)));
                sum_bytes += cap;
                sum_count += 1;
            }
        }
        assert_eq!(sum_bytes, pool.total_cached_bytes);
        assert_eq!(sum_count, pool.lru.len());
    }

    #[test]
    fn a_class_is_exact_when_small_and_within_an_eighth_when_large() {
        assert_eq!(class_bytes(4096), 4096);
        assert_eq!(class_bytes(1 << 20), 1 << 20);
        for size in [(1 << 20) + 1, 3_000_000, 123_456_789, (1 << 30) + 5] {
            let class = class_bytes(size);
            assert!(
                class >= size && class - size <= size / 8,
                "{size} -> {class}"
            );
            assert_eq!(class_bytes(class), class, "a class is its own class");
        }
    }

    #[test]
    fn varying_prefill_chunk_sizes_never_exceed_max_cached_bytes() {
        // Simulate hundreds of varying prefill chunk shapes (e.g. prefill_chunk_size=4096
        // with growing context lengths and multiple tensor intermediates per layer).
        let cap = 64 << 20; // 64 MiB cap
        let pool = Mutex::new(PoolInner::with_max_bytes(cap));
        let mut next_ptr = 0x1000usize;
        let mut alloc_count = 0usize;
        let mut reuse_count = 0usize;
        let mut freed = Vec::new();

        for step in 0..400usize {
            // Mix of varying prefill chunks (2 MiB .. 18 MiB) and small decode intermediates.
            let raw_sizes = [
                (step % 37 + 1) * 512 * 1024,       // 0.5 MiB .. 18.5 MiB
                ((step * 7) % 53 + 1) * 256 * 1024, // 0.25 MiB .. 13.25 MiB
                4096 * ((step % 5) + 1),            // small hot decode buffers
            ];
            let mut live = Vec::new();
            for raw in raw_sizes {
                let class = class_bytes(raw);
                let ptr = {
                    let mut inner = pool.lock().unwrap();
                    if let Some(p) = inner.acquire(class) {
                        reuse_count += 1;
                        p
                    } else {
                        alloc_count += 1;
                        let p = next_ptr;
                        next_ptr += 0x1000;
                        p
                    }
                };
                live.push((class, ptr));
            }

            for (class, ptr) in live {
                release_with(&pool, class, ptr, None, |evicted_ptr| {
                    // Verify lock is NOT held while invoking the free callback.
                    assert!(pool.try_lock().is_ok());
                    freed.push(evicted_ptr);
                });
                assert_invariants(&pool.lock().unwrap());
            }
        }

        let inner = pool.lock().unwrap();
        assert!(inner.total_cached_bytes() <= cap);
        assert!(reuse_count > 0, "expected hot size classes to be reused");
        assert!(!freed.is_empty(), "expected LRU evictions under cap");
        // Every allocated pointer is either still cached or was freed exactly once.
        assert_eq!(inner.lru.len() + freed.len(), alloc_count);
    }

    #[test]
    fn exact_lru_eviction_order_and_freed_callback_count() {
        let pool = Mutex::new(PoolInner::with_max_bytes(300));
        let mut freed = Vec::new();

        // Fill pool: A(100) at tick 0, B(100) at tick 1, C(100) at tick 2.
        release_with(&pool, 100, 1, None, |p| freed.push(p));
        release_with(&pool, 100, 2, None, |p| freed.push(p));
        release_with(&pool, 100, 3, None, |p| freed.push(p));
        assert!(freed.is_empty());
        assert_eq!(pool.lock().unwrap().total_cached_bytes(), 300);

        // Reuse C (MRU in size-100 bucket) and release a distinct size-50 buffer D,
        // then release C back so recency order becomes: A(oldest), B, D, C(newest).
        assert_eq!(pool.lock().unwrap().acquire(100), Some(3));
        release_with(&pool, 50, 4, None, |p| freed.push(p));
        assert!(freed.is_empty()); // 200 + 50 <= 300
        release_with(&pool, 100, 3, None, |p| freed.push(p));
        // 250 + 100 = 350 > 300 -> must evict A (ptr 1), oldest globally!
        assert_eq!(freed, vec![1]);
        assert_invariants(&pool.lock().unwrap());

        // Now cached: B(100, tick 1), D(50, tick 3), C(100, tick 4) => total 250.
        // Release E(200): 250 + 200 = 450 > 300 -> must evict B(100) then D(50) in exact LRU order!
        release_with(&pool, 200, 5, None, |p| freed.push(p));
        assert_eq!(freed, vec![1, 2, 4]);
        assert_eq!(freed.len(), 3);
        {
            let inner = pool.lock().unwrap();
            assert_eq!(inner.total_cached_bytes(), 300); // C(100) + E(200)
            assert_invariants(&inner);
        }

        // Verify C(100) and E(200) are the exact remaining cached buffers.
        assert_eq!(pool.lock().unwrap().acquire(100), Some(3));
        assert_eq!(pool.lock().unwrap().acquire(200), Some(5));
        assert_eq!(pool.lock().unwrap().total_cached_bytes(), 0);
        assert_invariants(&pool.lock().unwrap());
    }

    #[test]
    fn oversized_buffer_immediately_freed_without_evicting_hot_buffers() {
        let pool = Mutex::new(PoolInner::with_max_bytes(1024));
        let mut freed = Vec::new();

        release_with(&pool, 512, 10, None, |p| freed.push(p));
        release_with(&pool, 512, 20, None, |p| freed.push(p));
        assert!(freed.is_empty());
        assert_eq!(pool.lock().unwrap().total_cached_bytes(), 1024);

        // Oversized buffer (2048 > 1024) must be freed immediately and leave both hot 512B buffers intact.
        release_with(&pool, 2048, 99, None, |p| freed.push(p));
        assert_eq!(freed, vec![99]);
        {
            let inner = pool.lock().unwrap();
            assert_eq!(inner.total_cached_bytes(), 1024);
            assert_invariants(&inner);
        }

        // Both hot buffers are still reusable without allocation.
        assert_eq!(pool.lock().unwrap().acquire(512), Some(20));
        assert_eq!(pool.lock().unwrap().acquire(512), Some(10));
        assert_eq!(pool.lock().unwrap().acquire(512), None);
    }

    #[test]
    fn zero_max_cached_bytes_disables_caching_and_frees_immediately() {
        let pool = Mutex::new(PoolInner::with_max_bytes(0));
        let mut freed = Vec::new();

        for (i, size) in [64usize, 4096, 1 << 20, 8 << 20].into_iter().enumerate() {
            let ptr = (i + 1) * 0x1000;
            release_with(&pool, size, ptr, None, |p| freed.push(p));
            assert_eq!(pool.lock().unwrap().acquire(size), None);
            assert_eq!(pool.lock().unwrap().total_cached_bytes(), 0);
            assert_invariants(&pool.lock().unwrap());
        }
        assert_eq!(freed, vec![0x1000, 0x2000, 0x3000, 0x4000]);
    }

    #[test]
    fn exact_size_hit_reuses_cached_buffer_without_allocation() {
        let mut pool = PoolInner::with_max_bytes(16 << 20);
        assert_eq!(pool.acquire(4096), None);

        assert!(pool.release(4096, 0xA000, None).is_empty());
        assert!(pool.release(4096, 0xB000, None).is_empty());
        assert_eq!(pool.total_cached_bytes(), 8192);

        // Exact size hit pops MRU buffer first without allocating or freeing.
        assert_eq!(pool.acquire(4096), Some(0xB000));
        assert_eq!(pool.total_cached_bytes(), 4096);
        assert_eq!(pool.acquire(4096), Some(0xA000));
        assert_eq!(pool.total_cached_bytes(), 0);
        assert_eq!(pool.acquire(4096), None);
        assert_invariants(&pool);
    }

    #[test]
    fn per_size_cap_evicts_oldest_in_class() {
        let mut pool = PoolInner::with_max_bytes(usize::MAX / 2);
        for i in 1..=MAX_POOLED_PER_SIZE {
            assert!(pool.release(128, i, None).is_empty());
        }
        assert_eq!(pool.total_cached_bytes(), MAX_POOLED_PER_SIZE * 128);

        // Releasing one more buffer of the same size evicts the oldest (ptr 1).
        assert_eq!(pool.release(128, 999, None), vec![1]);
        assert_eq!(pool.total_cached_bytes(), MAX_POOLED_PER_SIZE * 128);
        assert_invariants(&pool);
    }

    #[test]
    fn a_graph_keeps_its_buffers_until_it_is_retired() {
        let mut pool = PoolInner::with_max_bytes(1 << 20);
        let id = pool.begin_capture();
        assert_eq!(pool.capture(), Some(id));
        pool.end_capture(id);
        assert!(!pool.is_capturing());

        // Dropped after the capture, while the graph can still be replayed.
        assert!(pool.release(4096, 0xA, Some(id)).is_empty());
        assert_eq!(pool.acquire(4096), None);
        assert_eq!(pool.parked_bytes(), 4096);

        assert!(pool.retire(id).is_empty());
        assert_eq!(pool.parked_bytes(), 0);
        assert_eq!(pool.acquire(4096), Some(0xA));

        // A buffer that outlives the graph is recycled on its own drop.
        assert!(pool.release(8192, 0xB, Some(id)).is_empty());
        assert_eq!(pool.acquire(8192), Some(0xB));
        assert_invariants(&pool);
    }

    #[test]
    fn retiring_one_graph_leaves_the_others_buffers_alone() {
        let mut pool = PoolInner::with_max_bytes(0);
        let old = pool.begin_capture();
        pool.end_capture(old);
        let new = pool.begin_capture();
        assert!(pool.release(4096, 0xA, Some(old)).is_empty());
        assert!(pool.release(4096, 0xB, Some(new)).is_empty());

        // The pool holds nothing idle here, so a retired buffer goes to the driver.
        assert_eq!(pool.retire(old), vec![0xA]);
        assert_eq!(pool.capture(), Some(new));
        assert_eq!(pool.parked_bytes(), 4096);
        assert_eq!(pool.retire(new), vec![0xB]);
        assert!(!pool.is_capturing());
        assert_invariants(&pool);
    }

    #[test]
    fn memory_is_bounded_by_the_graphs_that_exist() {
        const LIVE: usize = 32;
        const BUFFERS: usize = 100;
        let mut pool = PoolInner::with_max_bytes(DEFAULT_POOL_MAX_BYTES);
        let mut graphs = VecDeque::new();
        let mut mallocs = 0usize;
        for _ in 0..500 {
            let id = pool.begin_capture();
            let bufs: Vec<usize> = (0..BUFFERS)
                .map(|_| {
                    pool.acquire(1 << 20).unwrap_or_else(|| {
                        mallocs += 1;
                        mallocs
                    })
                })
                .collect();
            for ptr in bufs {
                assert!(pool.release(1 << 20, ptr, pool.capture()).is_empty());
            }
            pool.end_capture(id);
            graphs.push_back(id);
            if graphs.len() > LIVE {
                pool.retire(graphs.pop_front().unwrap());
            }
            assert!(pool.parked_bytes() <= (LIVE * BUFFERS) << 20);
        }
        assert_invariants(&pool);
        assert!(pool.total_cached_bytes() <= BUFFERS << 20);
    }

    #[test]
    fn trim_evicts_largest_classes_first_and_releases_lock_before_free() {
        let pool = Mutex::new(PoolInner::with_max_bytes(10_000));
        release_with(&pool, 100, 1, None, |_| panic!("unexpected free"));
        release_with(&pool, 1000, 2, None, |_| panic!("unexpected free"));
        release_with(&pool, 4000, 3, None, |_| panic!("unexpected free"));
        release_with(&pool, 1000, 4, None, |_| panic!("unexpected free"));

        let mut freed = Vec::new();
        trim_with(&pool, 1100, |ptr| {
            assert!(pool.try_lock().is_ok());
            freed.push(ptr);
        });
        // Largest class (4000 -> ptr 3) evicted first, then oldest of 1000 (ptr 2).
        // Remaining: ptr 4 (1000) + ptr 1 (100) = 1100 <= 1100.
        assert_eq!(freed, vec![3, 2]);
        let inner = pool.lock().unwrap();
        assert_eq!(inner.total_cached_bytes(), 1100);
        assert_invariants(&inner);
    }

    #[test]
    fn parse_max_mb_handles_default_zero_and_custom_values() {
        assert_eq!(parse_max_mb(None), DEFAULT_POOL_MAX_BYTES);
        assert_eq!(parse_max_mb(Some("")), DEFAULT_POOL_MAX_BYTES);
        assert_eq!(parse_max_mb(Some("not-a-number")), DEFAULT_POOL_MAX_BYTES);
        assert_eq!(parse_max_mb(Some("0")), 0);
        assert_eq!(parse_max_mb(Some(" 0 ")), 0);
        assert_eq!(parse_max_mb(Some("512")), 512 << 20);
        assert_eq!(parse_max_mb(Some("4096")), 4096 << 20);
    }
}
