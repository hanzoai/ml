//! Bounded size-ratio & total-idle-byte LRU buffer pool for the Metal backend.
//!
//! Kept free of `objc2` / Metal FFI imports so the reuse bounds, eviction policy,
//! invariants, and env-var configuration are compiled and unit-tested on every
//! platform (both CPU-only and `--features metal`).

#![cfg_attr(not(feature = "metal"), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::Arc;

/// Default total idle-byte cap across both shared and private Metal buffer pools (512 MiB).
///
/// Overridable via [`METAL_BUFFER_CACHE_ENV`] (`HANZO_METAL_BUFFER_CACHE_MB`), where `0`
/// disables idle buffer caching and any positive integer sets the cap in MiB.
pub const DEFAULT_METAL_BUFFER_CACHE_MB: usize = 512;

/// Default total idle-byte cap in bytes (512 MiB).
pub const DEFAULT_METAL_BUFFER_CACHE_BYTES: usize = DEFAULT_METAL_BUFFER_CACHE_MB * 1024 * 1024;

/// Environment variable overriding the Metal idle buffer-pool cap in MiB.
pub const METAL_BUFFER_CACHE_ENV: &str = "HANZO_METAL_BUFFER_CACHE_MB";

/// Read the Metal buffer-pool idle cap from [`METAL_BUFFER_CACHE_ENV`].
///
/// Returns [`DEFAULT_METAL_BUFFER_CACHE_BYTES`] when unset or unparseable, and `0`
/// when explicitly set to `"0"` (disables idle caching).
pub fn buffer_cache_cap_from_env() -> usize {
    parse_cache_cap_mb(std::env::var(METAL_BUFFER_CACHE_ENV).ok().as_deref())
}

/// Parse an optional MiB string into a byte cap.
///
/// - `Some("0")` -> `0` (disables caching)
/// - `Some("<positive integer>")` -> `mb.saturating_mul(1024 * 1024)`
/// - `None` or unparseable -> [`DEFAULT_METAL_BUFFER_CACHE_BYTES`]
pub fn parse_cache_cap_mb(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(mb) => mb.saturating_mul(1024 * 1024),
        None => DEFAULT_METAL_BUFFER_CACHE_BYTES,
    }
}

/// Allocation size class for pooled Metal buffers: rounds up to the next power of two,
/// with `0` mapping to `1` (Metal rejects zero-length buffer allocations).
#[inline]
pub fn buf_size(size: usize) -> usize {
    size.checked_next_power_of_two().unwrap_or(size)
}

/// Maximum cached buffer byte length eligible for reuse when `requested` bytes are needed.
///
/// Strictly bounded at `2 * requested.max(1)`:
/// - Guarantees `buf_size(requested) <= max_reuse_size(requested)` for every `requested`,
///   so power-of-two allocations always hit their exact size class on reuse.
/// - Prevents small long-lived allocations (e.g. a 4-byte scalar or 4 KiB adapter tensor)
///   from ever reusing and pinning huge freed activation buffers (32 MiB - 2 GiB).
#[inline]
pub fn max_reuse_size(requested: usize) -> usize {
    requested.max(1).saturating_mul(2)
}

/// Storage-mode partition within [`MetalBufferCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PoolKind {
    Shared,
    Private,
}

struct PoolEntry<T> {
    buffer: Arc<T>,
    last_used: u64,
}

/// Returns `true` iff this pool holds the sole reference (`strong_count == 1` and
/// `weak_count == 0`, with `Acquire` ordering against any releasing drop on another thread).
#[inline]
fn is_idle<T>(buffer: &mut Arc<T>) -> bool {
    Arc::get_mut(buffer).is_some()
}

struct BucketPool<T> {
    /// Actual allocated byte length -> pooled entries of that length.
    buckets: BTreeMap<usize, Vec<PoolEntry<T>>>,
    /// Sum of `bucket_size * entries.len()` across all tracked buffers (live + idle).
    total_bytes: usize,
}

impl<T> BucketPool<T> {
    fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
            total_bytes: 0,
        }
    }

    fn insert(&mut self, size: usize, buffer: Arc<T>, tick: u64) {
        self.buckets
            .entry(size)
            .or_default()
            .push(PoolEntry {
                buffer,
                last_used: tick,
            });
        self.total_bytes = self.total_bytes.saturating_add(size);
    }

    fn drain_all_idle(&mut self, out: &mut Vec<Arc<T>>) {
        let mut empty_keys = Vec::new();
        for (&bucket_size, entries) in self.buckets.iter_mut() {
            let mut i = 0;
            while i < entries.len() {
                if is_idle(&mut entries[i].buffer) {
                    let removed = entries.swap_remove(i);
                    self.total_bytes = self.total_bytes.saturating_sub(bucket_size);
                    out.push(removed.buffer);
                } else {
                    i += 1;
                }
            }
            if entries.is_empty() {
                empty_keys.push(bucket_size);
            }
        }
        for key in empty_keys {
            self.buckets.remove(&key);
        }
    }

    fn idle_bytes(&mut self) -> usize {
        let mut idle = 0usize;
        for (&bucket_size, entries) in self.buckets.iter_mut() {
            for entry in entries.iter_mut() {
                if is_idle(&mut entry.buffer) {
                    idle = idle.saturating_add(bucket_size);
                }
            }
        }
        idle
    }

    #[cfg(test)]
    fn entry_count(&self) -> usize {
        self.buckets.values().map(Vec::len).sum()
    }
}

/// Combined shared + private Metal buffer pool with:
/// - O(log B) bounded size-ratio lookup (`[requested.max(1), max_reuse_size(requested)]`)
/// - Combined idle-byte cap across both storage modes
/// - Oversized-first, then LRU (oldest `last_used`, largest tie-breaker) eviction
/// - Zero-cost O(1) early exit on eviction when `total_pooled_bytes <= max_cached_bytes`
pub struct MetalBufferCache<T> {
    shared: BucketPool<T>,
    private: BucketPool<T>,
    next_tick: u64,
    max_cached_bytes: usize,
}

impl<T> MetalBufferCache<T> {
    /// Construct a cache with an explicit idle-byte cap (`0` disables idle caching).
    pub fn new(max_cached_bytes: usize) -> Self {
        Self {
            shared: BucketPool::new(),
            private: BucketPool::new(),
            next_tick: 0,
            max_cached_bytes,
        }
    }

    /// Construct a cache configured from [`METAL_BUFFER_CACHE_ENV`].
    pub fn from_env() -> Self {
        Self::new(buffer_cache_cap_from_env())
    }

    #[inline]
    fn pool_mut(&mut self, kind: PoolKind) -> &mut BucketPool<T> {
        match kind {
            PoolKind::Shared => &mut self.shared,
            PoolKind::Private => &mut self.private,
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.next_tick = self.next_tick.wrapping_add(1);
        self.next_tick
    }

    /// Configured maximum idle bytes retained across shared + private pools.
    pub fn max_cached_bytes(&self) -> usize {
        self.max_cached_bytes
    }

    /// Update the idle-byte cap and immediately evict any idle buffers exceeding the new cap.
    pub fn set_max_cached_bytes(&mut self, max_cached_bytes: usize) -> Vec<Arc<T>> {
        self.max_cached_bytes = max_cached_bytes;
        self.evict_excess_idle()
    }

    /// Total bytes tracked in the pool (both live and idle).
    pub fn total_pooled_bytes(&self) -> usize {
        self.shared
            .total_bytes
            .saturating_add(self.private.total_bytes)
    }

    /// Total bytes currently held idle (`strong_count == 1`) across shared + private pools.
    pub fn idle_bytes(&mut self) -> usize {
        self.shared
            .idle_bytes()
            .saturating_add(self.private.idle_bytes())
    }

    /// Total non-empty size buckets across shared + private pools.
    #[cfg(test)]
    pub fn bucket_count(&self) -> usize {
        self.shared.buckets.len() + self.private.buckets.len()
    }

    /// Total tracked buffer entries (live + idle) across shared + private pools.
    #[cfg(test)]
    pub fn entry_count(&self) -> usize {
        self.shared.entry_count() + self.private.entry_count()
    }

    /// Find an idle buffer in `kind` whose size is in
    /// `[requested_size.max(1), max_reuse_size(requested_size)]`.
    ///
    /// Returns the tightest-fitting size class in O(log B) tree seek, preferring the
    /// most recently used idle entry inside that bucket so redundant entries age out via LRU.
    pub fn find_available(&mut self, kind: PoolKind, requested_size: usize) -> Option<Arc<T>> {
        if self.max_cached_bytes == 0 {
            return None;
        }
        let min_size = requested_size.max(1);
        let max_size = max_reuse_size(requested_size);
        let tick = self.next_tick();
        let pool = self.pool_mut(kind);
        for (_bucket_size, entries) in pool.buckets.range_mut(min_size..=max_size) {
            for entry in entries.iter_mut().rev() {
                if is_idle(&mut entry.buffer) {
                    entry.last_used = tick;
                    return Some(Arc::clone(&entry.buffer));
                }
            }
        }
        None
    }

    /// Track a newly allocated buffer of `actual_size` bytes in `kind`.
    pub fn insert(&mut self, kind: PoolKind, actual_size: usize, buffer: Arc<T>) {
        let tick = self.next_tick();
        self.pool_mut(kind).insert(actual_size, buffer, tick);
    }

    /// Evict idle buffers until combined idle bytes across shared + private pools are
    /// `<= max_cached_bytes`.
    ///
    /// Policy:
    /// 1. O(1) fast exit when `total_pooled_bytes <= max_cached_bytes` (idle <= total).
    /// 2. If `max_cached_bytes == 0`, drains every idle buffer.
    /// 3. Evicts any single idle buffer whose size exceeds `max_cached_bytes` first so a
    ///    one-shot huge temporary never flushes smaller hot decode buffers.
    /// 4. If idle bytes still exceed `max_cached_bytes`, evicts remaining idle buffers in
    ///    LRU order (`last_used ASC`, breaking ties by `size DESC`).
    ///
    /// Live buffers (`strong_count > 1`) are never evicted or counted against the idle cap.
    pub fn evict_excess_idle(&mut self) -> Vec<Arc<T>> {
        if self.max_cached_bytes == 0 {
            return self.drain_all_idle();
        }
        if self.total_pooled_bytes() <= self.max_cached_bytes {
            return Vec::new();
        }

        let cap = self.max_cached_bytes;
        let mut evicted = Vec::new();
        let mut idle_bytes = 0usize;
        // (last_used, bucket_size, kind, index_in_bucket)
        let mut candidates: Vec<(u64, usize, PoolKind, usize)> = Vec::new();

        for kind in [PoolKind::Shared, PoolKind::Private] {
            let pool = self.pool_mut(kind);
            let mut empty_keys = Vec::new();
            for (&bucket_size, entries) in pool.buckets.iter_mut() {
                if bucket_size > cap {
                    let mut i = 0;
                    while i < entries.len() {
                        if is_idle(&mut entries[i].buffer) {
                            let removed = entries.swap_remove(i);
                            pool.total_bytes = pool.total_bytes.saturating_sub(bucket_size);
                            evicted.push(removed.buffer);
                        } else {
                            i += 1;
                        }
                    }
                    if entries.is_empty() {
                        empty_keys.push(bucket_size);
                    }
                } else {
                    for (idx, entry) in entries.iter_mut().enumerate() {
                        if is_idle(&mut entry.buffer) {
                            idle_bytes = idle_bytes.saturating_add(bucket_size);
                            candidates.push((entry.last_used, bucket_size, kind, idx));
                        }
                    }
                }
            }
            for key in empty_keys {
                pool.buckets.remove(&key);
            }
        }

        if idle_bytes <= cap {
            return evicted;
        }

        // Oldest last_used first; break ties by largest buffer first.
        candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

        let mut to_remove: Vec<(PoolKind, usize, usize)> = Vec::new();
        for (_last_used, bucket_size, kind, idx) in candidates {
            if idle_bytes <= cap {
                break;
            }
            idle_bytes = idle_bytes.saturating_sub(bucket_size);
            to_remove.push((kind, bucket_size, idx));
        }

        // Sort descending by index within each (kind, bucket_size) so `swap_remove`
        // never invalidates any remaining index to be removed.
        to_remove.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| b.2.cmp(&a.2))
        });

        for (kind, bucket_size, idx) in to_remove {
            let pool = self.pool_mut(kind);
            let remove_bucket = if let Some(entries) = pool.buckets.get_mut(&bucket_size) {
                let removed = entries.swap_remove(idx);
                pool.total_bytes = pool.total_bytes.saturating_sub(bucket_size);
                evicted.push(removed.buffer);
                entries.is_empty()
            } else {
                false
            };
            if remove_bucket {
                pool.buckets.remove(&bucket_size);
            }
        }

        evicted
    }

    /// Evict every idle (`strong_count == 1`) buffer from both shared and private pools.
    pub fn drain_all_idle(&mut self) -> Vec<Arc<T>> {
        let mut evicted = Vec::new();
        self.shared.drain_all_idle(&mut evicted);
        self.private.drain_all_idle(&mut evicted);
        evicted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct MockBuf {
        id: usize,
        len: usize,
    }

    fn alloc_mock(
        cache: &mut MetalBufferCache<MockBuf>,
        kind: PoolKind,
        requested: usize,
        next_id: &mut usize,
    ) -> (Arc<MockBuf>, Vec<Arc<MockBuf>>) {
        if let Some(buf) = cache.find_available(kind, requested) {
            return (buf, Vec::new());
        }
        let evicted = cache.evict_excess_idle();
        let alloc_len = buf_size(requested);
        let id = *next_id;
        *next_id += 1;
        let buf = Arc::new(MockBuf { id, len: alloc_len });
        cache.insert(kind, alloc_len, Arc::clone(&buf));
        (buf, evicted)
    }

    fn assert_invariants(cache: &mut MetalBufferCache<MockBuf>) {
        let mut expected_total = 0usize;
        for pool in [&cache.shared, &cache.private] {
            let mut pool_sum = 0usize;
            for (&bucket_size, entries) in &pool.buckets {
                assert!(
                    !entries.is_empty(),
                    "empty bucket {bucket_size} must be pruned"
                );
                for e in entries {
                    assert_eq!(e.buffer.len, bucket_size);
                }
                pool_sum += bucket_size * entries.len();
            }
            assert_eq!(pool.total_bytes, pool_sum);
            expected_total += pool_sum;
        }
        assert_eq!(cache.total_pooled_bytes(), expected_total);
    }

    #[test]
    fn test_parse_cache_cap_mb() {
        assert_eq!(parse_cache_cap_mb(None), DEFAULT_METAL_BUFFER_CACHE_BYTES);
        assert_eq!(
            parse_cache_cap_mb(Some("")),
            DEFAULT_METAL_BUFFER_CACHE_BYTES
        );
        assert_eq!(
            parse_cache_cap_mb(Some("invalid")),
            DEFAULT_METAL_BUFFER_CACHE_BYTES
        );
        assert_eq!(
            parse_cache_cap_mb(Some("-16")),
            DEFAULT_METAL_BUFFER_CACHE_BYTES
        );
        assert_eq!(parse_cache_cap_mb(Some("0")), 0);
        assert_eq!(parse_cache_cap_mb(Some(" 0 ")), 0);
        assert_eq!(parse_cache_cap_mb(Some("128")), 128 * 1024 * 1024);
        assert_eq!(parse_cache_cap_mb(Some(" 1024 ")), 1024 * 1024 * 1024);
        // Saturating on huge overflow values rather than panicking.
        assert_eq!(parse_cache_cap_mb(Some(&usize::MAX.to_string())), usize::MAX);
    }

    #[test]
    fn test_buf_size_and_max_reuse_size_invariants() {
        assert_eq!(buf_size(0), 1);
        assert_eq!(buf_size(1), 1);
        assert_eq!(buf_size(2), 2);
        assert_eq!(buf_size(3), 4);
        assert_eq!(buf_size(4096), 4096);
        assert_eq!(buf_size(4097), 8192);

        for &sz in &[
            0usize,
            1,
            2,
            3,
            4,
            7,
            8,
            15,
            16,
            1000,
            4096,
            4097,
            65536,
            1_000_000,
            1 << 20,
            (1 << 20) + 1,
            3 << 20,
            128 << 20,
        ] {
            let rounded = buf_size(sz);
            let max_r = max_reuse_size(sz);
            assert!(
                rounded <= max_r,
                "buf_size({sz})={rounded} must fit inside max_reuse_size({sz})={max_r}"
            );
            if sz > 0 {
                assert_eq!(max_r, sz * 2);
            }
        }
        assert_eq!(max_reuse_size(usize::MAX), usize::MAX);
    }

    #[test]
    fn test_small_allocation_never_pins_large_freed_buffer() {
        let mut cache = MetalBufferCache::<MockBuf>::new(512 << 20);
        let mut next_id = 1;

        // Allocate a 64 MiB temporary buffer and drop it so it sits idle in the pool.
        let (big, _) = alloc_mock(&mut cache, PoolKind::Private, 64 << 20, &mut next_id);
        let big_id = big.id;
        assert_eq!(big.len, 64 << 20);
        drop(big);

        // Requesting a 4-byte scalar or a 4 KiB tensor must NOT reuse the 64 MiB buffer.
        let (scalar, _) = alloc_mock(&mut cache, PoolKind::Private, 4, &mut next_id);
        assert_ne!(scalar.id, big_id);
        assert_eq!(scalar.len, 4);

        let (small, _) = alloc_mock(&mut cache, PoolKind::Private, 4096, &mut next_id);
        assert_ne!(small.id, big_id);
        assert_eq!(small.len, 4096);

        // Even a 16 MiB request must NOT reuse a 64 MiB buffer (4x > 2x cap).
        let (med, _) = alloc_mock(&mut cache, PoolKind::Private, 16 << 20, &mut next_id);
        assert_ne!(med.id, big_id);
        assert_eq!(med.len, 16 << 20);

        // A 32 MiB request (exact 2x boundary) or 64 MiB request DOES reuse the 64 MiB buffer.
        let (reused, _) = alloc_mock(&mut cache, PoolKind::Private, 32 << 20, &mut next_id);
        assert_eq!(reused.id, big_id);
        assert_eq!(reused.len, 64 << 20);

        // Keeping small/scalar alive does not pin the 64 MiB buffer once `reused` drops.
        drop(reused);
        let drained = cache.drain_all_idle();
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].id, big_id);
        assert_invariants(&mut cache);
    }

    #[test]
    fn test_tightest_fit_and_mru_within_bucket() {
        let mut cache = MetalBufferCache::<MockBuf>::new(64 << 20);

        // Insert exact non-power-of-two shared buffers (like `new_buffer_with_data`).
        let b12k = Arc::new(MockBuf { id: 1, len: 12_000 });
        let b16k = Arc::new(MockBuf { id: 2, len: 16_384 });
        cache.insert(PoolKind::Shared, 12_000, Arc::clone(&b12k));
        cache.insert(PoolKind::Shared, 16_384, Arc::clone(&b16k));
        drop(b12k);
        drop(b16k);

        // Request 10_000: both 12_000 and 16_384 are <= 20_000, must pick tightest fit (12_000).
        let hit = cache.find_available(PoolKind::Shared, 10_000).unwrap();
        assert_eq!(hit.id, 1);
        drop(hit);

        // Request 12_001: 12_000 too small, must pick 16_384.
        let hit2 = cache.find_available(PoolKind::Shared, 12_001).unwrap();
        assert_eq!(hit2.id, 2);
        drop(hit2);

        // Shared and Private pools stay strictly isolated.
        assert!(cache.find_available(PoolKind::Private, 10_000).is_none());
        assert_invariants(&mut cache);
    }

    #[test]
    fn test_oversized_evicted_before_small_hot_buffers() {
        // Cap = 1 MiB.
        let cap = 1 << 20;
        let mut cache = MetalBufferCache::<MockBuf>::new(cap);
        let mut next_id = 1;

        // Allocate 4 hot 64 KiB buffers (256 KiB total) and drop them so they are idle.
        let mut hot_ids = Vec::new();
        for _ in 0..4 {
            let (b, _) = alloc_mock(&mut cache, PoolKind::Private, 64 << 10, &mut next_id);
            hot_ids.push(b.id);
        }
        // Allocate a single 2 MiB (> cap) buffer MORE RECENTLY than the hot buffers, then drop it.
        let (huge, _) = alloc_mock(&mut cache, PoolKind::Private, 2 << 20, &mut next_id);
        let huge_id = huge.id;
        drop(huge);

        // Trigger eviction via a miss of a different size (128 KiB).
        let (_new_buf, evicted) =
            alloc_mock(&mut cache, PoolKind::Private, 128 << 10, &mut next_id);

        // Only the 2 MiB oversized buffer should be evicted; all hot 64 KiB buffers survive.
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].id, huge_id);
        assert!(cache.idle_bytes() <= cap);
        assert_invariants(&mut cache);
    }

    #[test]
    fn test_lru_eviction_across_shared_and_private_pools() {
        // Cap = 512 KiB across BOTH shared + private pools.
        let cap = 512 << 10;
        let mut cache = MetalBufferCache::<MockBuf>::new(cap);

        // Insert 4 x 256 KiB idle buffers across shared & private in chronological order.
        let b1 = Arc::new(MockBuf { id: 1, len: 256 << 10 });
        let b2 = Arc::new(MockBuf { id: 2, len: 256 << 10 });
        let b3 = Arc::new(MockBuf { id: 3, len: 256 << 10 });
        let b4 = Arc::new(MockBuf { id: 4, len: 256 << 10 });
        cache.insert(PoolKind::Shared, 256 << 10, Arc::clone(&b1));
        cache.insert(PoolKind::Private, 256 << 10, Arc::clone(&b2));
        cache.insert(PoolKind::Shared, 256 << 10, Arc::clone(&b3));
        cache.insert(PoolKind::Private, 256 << 10, Arc::clone(&b4));
        drop((b1, b2, b3, b4));

        // Touch b1 (shared) via reuse? Wait: b3 is at the back of shared[256 KiB], so rev() hits b3.
        // Instead verify oldest two (b1, b2) are evicted when bringing 1024 KiB -> 512 KiB.
        assert_eq!(cache.idle_bytes(), 1024 << 10);
        let evicted = cache.evict_excess_idle();
        assert_eq!(evicted.len(), 2);
        let mut evicted_ids: Vec<usize> = evicted.iter().map(|b| b.id).collect();
        evicted_ids.sort_unstable();
        assert_eq!(evicted_ids, vec![1, 2]);
        assert_eq!(cache.idle_bytes(), 512 << 10);
        assert_invariants(&mut cache);
    }

    #[test]
    fn test_live_buffers_are_never_evicted_or_counted_against_idle_cap() {
        // Cap = 256 KiB, but hold 2 MiB of live buffers (simulating model weights).
        let cap = 256 << 10;
        let mut cache = MetalBufferCache::<MockBuf>::new(cap);
        let mut next_id = 1;

        let (weight1, _) = alloc_mock(&mut cache, PoolKind::Shared, 1 << 20, &mut next_id);
        let (weight2, _) = alloc_mock(&mut cache, PoolKind::Shared, 1 << 20, &mut next_id);

        // Add 256 KiB of idle buffers — must ALL survive because live weights do not count as idle.
        let (idle1, _) = alloc_mock(&mut cache, PoolKind::Private, 128 << 10, &mut next_id);
        let (idle2, _) = alloc_mock(&mut cache, PoolKind::Private, 128 << 10, &mut next_id);
        let (id1, id2) = (idle1.id, idle2.id);
        drop((idle1, idle2));

        let evicted = cache.evict_excess_idle();
        assert!(evicted.is_empty());
        assert_eq!(cache.idle_bytes(), 256 << 10);

        // Add a distinct 32 KiB buffer (max_reuse_size=64 KiB < 128 KiB, so it misses and allocates).
        let (idle3, _) = alloc_mock(&mut cache, PoolKind::Private, 128 << 10, &mut next_id);
        assert_eq!(idle3.id, id2); // MRU reuse within 128 KiB bucket
        drop(idle3);
        let (extra1, _) = alloc_mock(&mut cache, PoolKind::Private, 32 << 10, &mut next_id);
        assert_eq!(extra1.len, 32 << 10);
        drop(extra1);
        let evicted = cache.evict_excess_idle();
        // idle1 (oldest, 128 KiB) evicted -> remaining idle = 128 KiB (idle2) + 32 KiB (extra1) = 160 KiB <= 256 KiB.
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].id, id1);
        assert_eq!(cache.idle_bytes(), 160 << 10);

        // Even draining all idle buffers keeps live weights intact.
        let drained = cache.drain_all_idle();
        assert_eq!(drained.len(), 2);
        assert_eq!(cache.idle_bytes(), 0);
        assert_eq!(cache.entry_count(), 2);
        assert_eq!(Arc::strong_count(&weight1), 2);
        assert_eq!(Arc::strong_count(&weight2), 2);
        assert_invariants(&mut cache);
    }

    #[test]
    fn test_zero_cap_disables_caching_and_evicts_all_idle() {
        let mut cache = MetalBufferCache::<MockBuf>::new(0);
        let mut next_id = 1;

        let (b1, ev1) = alloc_mock(&mut cache, PoolKind::Private, 4096, &mut next_id);
        assert!(ev1.is_empty());
        let id1 = b1.id;
        drop(b1);

        // With cap=0, find_available must NOT reuse b1; next allocation must evict b1 and allocate b2.
        assert!(cache.find_available(PoolKind::Private, 4096).is_none());
        let (b2, ev2) = alloc_mock(&mut cache, PoolKind::Private, 4096, &mut next_id);
        assert_ne!(b2.id, id1);
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].id, id1);
        assert_eq!(cache.idle_bytes(), 0);

        drop(b2);
        let drained = cache.drain_all_idle();
        assert_eq!(drained.len(), 1);
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.bucket_count(), 0);
        assert_invariants(&mut cache);
    }

    #[test]
    fn test_multiple_evictions_same_bucket_swap_remove_safety() {
        // Verify removing multiple entries from the exact same bucket preserves all live entries
        // and never panics or mis-indexes.
        let mut cache = MetalBufferCache::<MockBuf>::new(8192);
        let mut live = Vec::new();
        for i in 0..10 {
            let b = Arc::new(MockBuf { id: i, len: 4096 });
            cache.insert(PoolKind::Private, 4096, Arc::clone(&b));
            if i % 2 == 0 {
                live.push(b); // keep even ids live (5 live = 20 KiB)
            }
            // odd ids (1, 3, 5, 7, 9) become idle (5 idle = 20 KiB > 8 KiB cap)
        }
        assert_eq!(cache.idle_bytes(), 5 * 4096);
        let evicted = cache.evict_excess_idle();
        // Need to evict 3 idle buffers to bring 20 KiB -> 8 KiB: oldest odd ids 1, 3, 5.
        assert_eq!(evicted.len(), 3);
        let mut ev_ids: Vec<usize> = evicted.iter().map(|b| b.id).collect();
        ev_ids.sort_unstable();
        assert_eq!(ev_ids, vec![1, 3, 5]);
        assert_eq!(cache.idle_bytes(), 8192);
        assert_eq!(cache.entry_count(), 7); // 5 live + 2 idle
        for b in &live {
            assert_eq!(Arc::strong_count(b), 2);
        }
        assert_invariants(&mut cache);
    }

    #[test]
    fn test_device_cpu_clear_buffer_cache_is_noop() {
        crate::Device::Cpu
            .clear_buffer_cache()
            .expect("CPU clear_buffer_cache must be a no-op Ok(())");
        crate::Device::Cpu.trim();
    }
}
