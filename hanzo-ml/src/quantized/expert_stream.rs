//! Disk-streaming LRU expert cache: the low-memory mode for large MoE GGUFs.
//!
//! Each GGUF MoE layer stores its routed experts as three stacked `[n_experts, n, k]` banks
//! (`ffn_{gate,up,down}_exps`). Instead of loading them resident, keep them on NVMe and stream one
//! expert's `[n, k]` slice on demand: pin -> per-bank LRU -> pread (+ fadvise DONTNEED). Resident
//! RAM is then `pinned + LRU` slabs -- bounded, not the whole model. One bank per layer x projection.
//!
//! Bit-exact: a streamed expert is the same file bytes the resident slice holds, so
//! `indexed_moe_forward` yields identical output; only the fetch path changes.

use crate::Result;
use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::GgmlDType;

/// Runtime gate, default OFF so resident behaviour is unchanged. The loader flips it on.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Explicit cache byte budget (0 = auto-size from live OS available memory).
static BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bypass OS file page cache (`F_NOCACHE` on macOS/iOS, `POSIX_FADV_DONTNEED` on Linux) for
/// deterministic low-RAM execution and honest streaming benchmarks.
static NO_PAGE_CACHE: AtomicBool = AtomicBool::new(false);


/// First-class device & memory tier presets covering mobile/iOS SSD streaming through
/// consoles, handheld APUs, laptops, and workstations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum LowMemoryProfile {
    /// Automatic hardware probe (desktop / workstation / datacenter default).
    #[default]
    Auto = 0,
    /// 2–4 GB RAM (mobile / iOS / edge): 256 MiB streamed expert LRU + page-cache bypass.
    Ultra = 1,
    /// 4–8 GB RAM (mobile / thin laptop): 1 GiB streamed expert LRU + page-cache bypass.
    Mobile = 2,
    /// 8–16 GB RAM (laptops / unified-memory notebooks): 2 GiB streamed expert LRU (~3.9 GiB peak RAM) + page-cache bypass.
    Laptop = 3,
    /// 12–16 GB UMA console / compact GPU: resident weights, Int8 KV, 1024-tok prefill chunk.
    Console = 4,
    /// 16–24 GB UMA handheld / mobile APU: resident weights, Int8 KV, 2048-tok prefill chunk.
    Handheld = 5,
    /// Unconstrained desktop / server GPU (resident weights, auto KV).
    Desktop = 6,
    /// 16–24 GB RAM streaming workstation / default SSD-streamed profile: 8 GiB expert LRU (~9.9 GiB peak RAM) + page-cache bypass.
    Workstation = 7,
}

impl LowMemoryProfile {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::Ultra),
            2 => Some(Self::Mobile),
            3 => Some(Self::Laptop),
            4 => Some(Self::Console),
            5 => Some(Self::Handheld),
            6 => Some(Self::Desktop),
            7 => Some(Self::Workstation),
            _ => None,
        }
    }

    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ultra" | "ios" | "edge" | "256m" => Ok(Self::Ultra),
            "mobile" | "phone" | "1g" | "1gb" => Ok(Self::Mobile),
            "laptop" | "macos" | "2g" | "2gb" => Ok(Self::Laptop),
            "workstation" | "8g" | "8gb" | "stream" => Ok(Self::Workstation),
            "console" => Ok(Self::Console),
            "handheld" | "apu" => Ok(Self::Handheld),
            "desktop" | "resident" | "off" => Ok(Self::Desktop),
            other => Err(format!(
                "unknown low-memory profile `{other}` (expected auto|ultra|mobile|laptop|workstation|console|handheld|desktop)"
            )),
        }
    }

    pub const fn streams_experts(self) -> bool {
        matches!(self, Self::Ultra | Self::Mobile | Self::Laptop | Self::Workstation)
    }

    pub const fn default_budget_bytes(self) -> Option<u64> {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        match self {
            Self::Ultra => Some(256 * MIB),
            Self::Mobile => Some(GIB),
            Self::Laptop => Some(2 * GIB),
            Self::Workstation => Some(8 * GIB),
            Self::Auto | Self::Console | Self::Handheld | Self::Desktop => None,
        }
    }

    pub const fn default_no_page_cache(self) -> bool {
        matches!(self, Self::Ultra | Self::Mobile | Self::Laptop | Self::Workstation)
    }

    pub const fn prefers_compact_kv(self) -> bool {
        matches!(
            self,
            Self::Ultra
                | Self::Mobile
                | Self::Laptop
                | Self::Workstation
                | Self::Console
                | Self::Handheld
        )
    }

    pub const fn recommended_prefill_chunk(self) -> Option<usize> {
        match self {
            Self::Ultra => Some(256),
            Self::Mobile => Some(512),
            Self::Laptop | Self::Console => Some(1024),
            Self::Workstation | Self::Handheld => Some(2048),
            Self::Auto | Self::Desktop => None,
        }
    }

    /// Apply this preset to the global streaming runtime. Explicit `--mem-budget` /
    /// `--no-page-cache` overrides called afterward take precedence.
    pub fn apply(self) {
        if self.streams_experts() {
            set_enabled(true);
            set_budget_bytes(self.default_budget_bytes());
        } else if matches!(self, Self::Console | Self::Handheld | Self::Desktop) {
            set_enabled(false);
            set_budget_bytes(None);
        }
        if self.default_no_page_cache() {
            set_no_page_cache(true);
        }
    }
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Set an explicit total expert-cache budget in bytes (e.g. `256 * 1024 * 1024` for 256 MiB).
/// Passing `None` or `Some(0)` reverts to auto-sizing from live OS available memory.
pub fn set_budget_bytes(bytes: Option<u64>) {
    BUDGET_BYTES.store(bytes.unwrap_or(0), Ordering::Relaxed);
}

pub fn budget_bytes() -> Option<u64> {
    let b = BUDGET_BYTES.load(Ordering::Relaxed);
    (b > 0).then_some(b)
}

/// Toggle OS page-cache bypass on streamed expert file descriptors (`F_NOCACHE` / `DONTNEED`).
pub fn set_no_page_cache(on: bool) {
    NO_PAGE_CACHE.store(on, Ordering::Relaxed);
}

pub fn no_page_cache() -> bool {
    NO_PAGE_CACHE.load(Ordering::Relaxed)
}

/// Evict model weight files from the OS page cache before load (rootless cold-cache benchmarking).
static EVICT_PAGE_CACHE: AtomicBool = AtomicBool::new(false);

pub fn set_evict_page_cache(on: bool) {
    EVICT_PAGE_CACHE.store(on, Ordering::Relaxed);
}

pub fn evict_page_cache() -> bool {
    EVICT_PAGE_CACHE.load(Ordering::Relaxed)
}

/// Evict a single model file from the OS page cache without root privileges:
/// - Linux: `posix_fadvise(POSIX_FADV_DONTNEED)`
/// - macOS: read-only `mmap` + `msync(MS_INVALIDATE)`
/// - Other platforms: best-effort no-op.
pub fn evict_file_page_cache(path: &std::path::Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len > 0 {
            unsafe {
                let _ = libc::posix_fadvise(
                    file.as_raw_fd(),
                    0,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len > 0 {
            unsafe {
                let ptr = libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                );
                if ptr != libc::MAP_FAILED {
                    let _ = libc::msync(ptr, len, libc::MS_INVALIDATE);
                    let _ = libc::munmap(ptr, len);
                }
            }
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = path;
    }
    Ok(())
}

/// Aggregate telemetry snapshot across all live streamed expert banks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    pub banks: usize,
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub resident_bytes: u64,
    pub total_cap_slots: usize,
    pub pinned_slots: usize,
}

/// Snapshot aggregate cache statistics across all live streamed expert banks.
pub fn stats() -> StreamStats {
    let banks = registry().lock().expect("registry lock").live();
    let mut out = StreamStats {
        banks: banks.len(),
        ..Default::default()
    };
    for b in &banks {
        let st = b.inner.lock().expect("expert bank lock poisoned");
        out.hits += st.hits;
        out.misses += st.misses;
        out.bytes_read += st.misses.saturating_mul(b.expert_bytes as u64);
        out.resident_bytes += ((st.lru.len() + st.pinned.len()) as u64)
            .saturating_mul(b.expert_bytes as u64);
        out.total_cap_slots += st.cap;
        out.pinned_slots += st.pinned.len();
    }
    out
}

/// Reserved out of the RAM budget for page cache and activations (desktop Linux/macOS).
const PAGE_CACHE_RESERVE: u64 = 2_500_000_000;
const ACTIVATION_RESERVE: u64 = 1_200_000_000;
/// On iOS, `F_NOCACHE` bypasses the file page cache so page-cache reserve is 0, and Jetsam
/// headroom (`os_proc_available_memory()`) is typically 2-6 GB; reserving 384 MB for activations
/// and Metal command buffers leaves real room for the expert LRU instead of clamping to cap=1.
const IOS_PAGE_CACHE_RESERVE: u64 = 0;
const IOS_ACTIVATION_RESERVE: u64 = 384_000_000;
/// Fraction of MemAvailable the cache may claim.
const BUDGET_FRACTION: f64 = 0.88;
/// Fraction of a bank's cap auto-pinned from the learned usage sidecar.
const PIN_FRACTION: f64 = 0.25;
/// Max hot-set swaps per [`repin`] pass. Four-swap cap: bounds work and
/// stops a single turn from churning the whole tier.
const REPIN_MAX_SWAPS: usize = 4;

/// One stacked `[n_experts, n, k]` GGUF expert bank kept on disk.
pub struct ExpertStreamBank {
    /// Tensor name; the sidecar key for learned pinning.
    name: String,
    file: File,
    /// Byte offset of expert 0 in the file.
    base_offset: u64,
    /// Bytes per expert (`n*k / block_size * type_size`).
    expert_bytes: usize,
    n_experts: usize,
    dtype: GgmlDType,
    n: usize,
    k: usize,
    inner: Mutex<BankState>,
}

struct BankState {
    /// Max experts in the LRU; the pinned set is separate.
    cap: usize,
    clock: u64,
    lru: HashMap<u32, LruEntry>,
    pinned: HashMap<u32, Arc<[u8]>>,
    /// Per-expert routing frequency this run, persisted for pinning next run. The long-term
    /// signal: never decayed, so `.coli_usage`-style pinning stays stable across runs.
    usage: Vec<u64>,
    /// Per-expert session heat: the short-term signal `repin` adapts on. Halved each pass
    /// (`tier_decay`) so recent routing dominates and a warm expert cools once it stops
    /// being picked. Distinct from `usage` precisely because it is decayed.
    heat: Vec<u32>,
    hits: u64,
    misses: u64,
}

struct LruEntry {
    bytes: Arc<[u8]>,
    used: u64,
}

impl ExpertStreamBank {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        name: String,
        path: &std::path::Path,
        base_offset: u64,
        expert_bytes: usize,
        n_experts: usize,
        dtype: GgmlDType,
        n: usize,
        k: usize,
    ) -> Result<Arc<Self>> {
        let file = File::open(path)?;
        configure_fd_nocache(&file);
        let bank = Arc::new(Self {
            name,
            file,
            base_offset,
            expert_bytes,
            n_experts,
            dtype,
            n,
            k,
            // cap starts at 1 (never 0: a miss must be admittable); `finalize` sizes it from RAM.
            inner: Mutex::new(BankState {
                cap: 1,
                clock: 0,
                lru: HashMap::new(),
                pinned: HashMap::new(),
                usage: vec![0; n_experts],
                heat: vec![0; n_experts],
                hits: 0,
                misses: 0,
            }),
        });
        registry().lock().expect("registry lock").register(&bank);
        Ok(bank)
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    pub fn expert_dims(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    pub fn expert_bytes(&self) -> usize {
        self.expert_bytes
    }

    /// Full size of the bank as if resident (shape/size accounting only).
    pub fn logical_bytes(&self) -> usize {
        self.expert_bytes * self.n_experts
    }

    /// pinned -> LRU -> disk (drops bank lock during disk I/O so concurrent readers do not stall).
    pub fn fetch(&self, eid: u32) -> Result<Arc<[u8]>> {
        {
            let mut guard = self.inner.lock().expect("expert bank lock poisoned");
            let st = &mut *guard;
            if (eid as usize) < st.usage.len() {
                st.usage[eid as usize] = st.usage[eid as usize].saturating_add(1);
                st.heat[eid as usize] = st.heat[eid as usize].saturating_add(1);
            }
            if let Some(bytes) = st.pinned.get(&eid) {
                st.hits += 1;
                return Ok(bytes.clone());
            }
            if let Some(entry) = st.lru.get_mut(&eid) {
                st.hits += 1;
                st.clock += 1;
                entry.used = st.clock;
                return Ok(entry.bytes.clone());
            }
            st.misses += 1;
        }
        let bytes = self.read_expert(eid)?;
        let mut guard = self.inner.lock().expect("expert bank lock poisoned");
        let st = &mut *guard;
        if let Some(existing) = st.pinned.get(&eid) {
            return Ok(existing.clone());
        }
        if let Some(entry) = st.lru.get_mut(&eid) {
            st.clock += 1;
            entry.used = st.clock;
            return Ok(entry.bytes.clone());
        }
        self.admit_protecting(st, eid, bytes.clone(), &[]);
        Ok(bytes)
    }

    /// Batch-resolved concurrent fetch for all unique experts in `eids`.
    /// Resolves all hits under lock, drops the lock, reads all misses in parallel via positional
    /// `pread`/`seek_read`, and admits misses while protecting active batch members from evicting
    /// one another.
    pub fn fetch_batch(&self, eids: &[u32]) -> Result<HashMap<u32, Arc<[u8]>>> {
        let mut unique: Vec<u32> = Vec::with_capacity(eids.len());
        for &eid in eids {
            if !unique.contains(&eid) {
                unique.push(eid);
            }
        }
        let mut out: HashMap<u32, Arc<[u8]>> = HashMap::with_capacity(unique.len());
        let mut misses: Vec<u32> = Vec::new();
        {
            let mut guard = self.inner.lock().expect("expert bank lock poisoned");
            let st = &mut *guard;
            for &eid in &unique {
                if (eid as usize) < st.usage.len() {
                    st.usage[eid as usize] = st.usage[eid as usize].saturating_add(1);
                    st.heat[eid as usize] = st.heat[eid as usize].saturating_add(1);
                }
                if let Some(bytes) = st.pinned.get(&eid) {
                    st.hits += 1;
                    out.insert(eid, bytes.clone());
                } else if let Some(entry) = st.lru.get_mut(&eid) {
                    st.hits += 1;
                    st.clock += 1;
                    entry.used = st.clock;
                    out.insert(eid, entry.bytes.clone());
                } else {
                    st.misses += 1;
                    misses.push(eid);
                }
            }
        }
        if misses.is_empty() {
            return Ok(out);
        }
        let fetched: Vec<Result<(u32, Arc<[u8]>)>> = if misses.len() == 1 {
            let eid = misses[0];
            vec![self.read_expert(eid).map(|b| (eid, b))]
        } else {
            let max_threads = misses.len().min(8);
            let chunk_size = misses.len().div_ceil(max_threads);
            let mut results: Vec<Result<(u32, Arc<[u8]>)>> = Vec::with_capacity(misses.len());
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(max_threads);
                for chunk in misses.chunks(chunk_size) {
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&eid| self.read_expert(eid).map(|b| (eid, b)))
                            .collect::<Vec<_>>()
                    }));
                }
                for h in handles {
                    results.extend(h.join().expect("expert_stream concurrent pread panicked"));
                }
            });
            results
        };
        let mut loaded: Vec<(u32, Arc<[u8]>)> = Vec::with_capacity(misses.len());
        for res in fetched {
            loaded.push(res?);
        }
        {
            let mut guard = self.inner.lock().expect("expert bank lock poisoned");
            let st = &mut *guard;
            for (eid, bytes) in loaded {
                if !st.pinned.contains_key(&eid) && !st.lru.contains_key(&eid) {
                    self.admit_protecting(st, eid, bytes.clone(), &unique);
                }
                out.insert(eid, bytes);
            }
        }
        Ok(out)
    }

    /// Demote LRU entries (e.g. non-tail prefill union experts) to the eviction tail so decode
    /// begins with early-layer / recent experts still warm.
    pub fn demote(&self, eids: &[u32]) {
        let mut guard = self.inner.lock().expect("expert bank lock poisoned");
        let st = &mut *guard;
        let stale_tick = st.clock.saturating_sub(1u64 << 40);
        for &eid in eids {
            if let Some(entry) = st.lru.get_mut(&eid) {
                entry.used = entry.used.min(stale_tick);
            }
        }
    }

    fn admit(&self, st: &mut BankState, eid: u32, bytes: Arc<[u8]>) {
        self.admit_protecting(st, eid, bytes, &[]);
    }

    fn admit_protecting(&self, st: &mut BankState, eid: u32, bytes: Arc<[u8]>, protected: &[u32]) {
        if st.lru.len() >= st.cap {
            let victim = st
                .lru
                .iter()
                .filter(|(k, _)| !protected.contains(k))
                .min_by_key(|(_, e)| e.used)
                .or_else(|| st.lru.iter().min_by_key(|(_, e)| e.used))
                .map(|(&k, _)| k);
            if let Some(v) = victim {
                st.lru.remove(&v);
            }
        }
        st.clock += 1;
        let used = st.clock;
        st.lru.insert(eid, LruEntry { bytes, used });
    }

    fn read_expert(&self, eid: u32) -> Result<Arc<[u8]>> {
        let off = self.base_offset + eid as u64 * self.expert_bytes as u64;
        let mut buf = vec![0u8; self.expert_bytes];
        read_exact_at(&self.file, &mut buf, off)?;
        fadvise_dontneed(&self.file, off, self.expert_bytes as u64);
        Ok(Arc::from(buf.into_boxed_slice()))
    }

    /// Load `eid` into the pinned hot-set (idempotent).
    pub fn pin(&self, eid: u32) -> Result<()> {
        let mut st = self.inner.lock().expect("expert bank lock poisoned");
        if st.pinned.contains_key(&eid) {
            return Ok(());
        }
        let bytes = if let Some(entry) = st.lru.remove(&eid) {
            entry.bytes
        } else {
            drop(st);
            let b = self.read_expert(eid)?;
            st = self.inner.lock().expect("expert bank lock poisoned");
            b
        };
        st.pinned.insert(eid, bytes);
        Ok(())
    }

    /// Live tier adaptation (`--repin`). Decay the session heat, then swap up to
    /// [`REPIN_MAX_SWAPS`] of the coldest pinned experts for the hottest streamed ones, each
    /// only when the heat gap clears the hysteresis margin ([`tier_pick_swap`]). Correctness
    /// neutral: the pinned *set* changes, never the bytes -- a promoted expert is the same
    /// file slice it would stream, so `indexed_moe_forward` output is bit-identical. Cold
    /// experts fall back to the LRU (still warm), hot experts come from the LRU or disk.
    /// Call at a turn boundary. Returns the number of swaps performed.
    pub fn repin(&self, max_swaps: usize) -> Result<usize> {
        let mut guard = self.inner.lock().expect("expert bank lock poisoned");
        let st = &mut *guard;
        tier_decay(&mut st.heat);
        let mut swaps = 0usize;
        while swaps < max_swaps {
            let pinned: Vec<u32> = st.pinned.keys().copied().collect();
            let Some((slot, hot, _gain)) = tier_pick_swap(&st.heat, &pinned) else {
                break;
            };
            let cold = pinned[slot];
            // Demote the cold expert to the LRU: still resident, still a bit-identical hit.
            if let Some(bytes) = st.pinned.remove(&cold) {
                self.admit(st, cold, bytes);
            }
            // Promote the hot expert: reuse an LRU copy if present, else read it from disk.
            let bytes = match st.lru.remove(&hot) {
                Some(entry) => entry.bytes,
                None => self.read_expert(hot)?,
            };
            st.pinned.insert(hot, bytes);
            swaps += 1;
        }
        Ok(swaps)
    }

    /// Background-thread readahead (router-lookahead): warm `eid` into the LRU ahead of the
    /// `fetch` that needs it, overlapping disk I/O with compute. The read owns its bytes in an
    /// `Arc` (unlike a bare `WILLNEED` page-cache hint, which memory pressure can re-evict), so
    /// a later `fetch` is a guaranteed hit on identical bytes -- correctness neutral. Skips
    /// experts already resident. Runs on the shared prefetch worker; never on the caller.
    fn prefetch_resident(&self, eid: u32) -> Result<()> {
        {
            let st = self.inner.lock().expect("expert bank lock poisoned");
            if st.pinned.contains_key(&eid) || st.lru.contains_key(&eid) {
                return Ok(());
            }
        }
        // Read without the lock so concurrent fetches on this bank are not stalled by disk.
        let bytes = self.read_expert(eid)?;
        let mut guard = self.inner.lock().expect("expert bank lock poisoned");
        let st = &mut *guard;
        // Re-check: a fetch may have admitted it while we were reading.
        if st.pinned.contains_key(&eid) || st.lru.contains_key(&eid) {
            return Ok(());
        }
        self.admit(st, eid, bytes);
        Ok(())
    }

    /// Enqueue a router-lookahead prefetch of `eid`. Best effort and
    /// non-blocking: dropped when disabled, out of range, or the worker queue is full -- a
    /// missed prefetch only costs a later on-demand `fetch`, never correctness.
    pub fn prefetch(self: &Arc<Self>, eid: u32) {
        if !prefetch_enabled() || eid as usize >= self.n_experts {
            return;
        }
        let _ = prefetcher().try_send(PrefetchJob {
            bank: Arc::downgrade(self),
            eid,
        });
    }

    /// Sized by [`finalize`] from RAM; also settable directly.
    pub fn set_cap(&self, cap: usize) {
        let mut st = self.inner.lock().expect("expert bank lock poisoned");
        st.cap = cap.max(1);
    }

    /// `(pinned, cached, cap, hits, misses)`.
    pub fn stats(&self) -> (usize, usize, usize, u64, u64) {
        let st = self.inner.lock().expect("expert bank lock poisoned");
        (st.pinned.len(), st.lru.len(), st.cap, st.hits, st.misses)
    }

    pub fn resident_bytes(&self) -> usize {
        let st = self.inner.lock().expect("expert bank lock poisoned");
        (st.pinned.len() + st.lru.len()) * self.expert_bytes
    }

    fn usage_snapshot(&self) -> Vec<(u32, u64)> {
        let st = self.inner.lock().expect("expert bank lock poisoned");
        st.usage
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 0)
            .map(|(e, &c)| (e as u32, c))
            .collect()
    }
}

/// Every live bank + the usage sidecar path, so one budget sizes all banks and one pass pins.
struct Registry {
    banks: Vec<Weak<ExpertStreamBank>>,
    sidecar: Option<PathBuf>,
}

fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(Registry {
            banks: Vec::new(),
            sidecar: None,
        })
    })
}

impl Registry {
    fn register(&mut self, bank: &Arc<ExpertStreamBank>) {
        self.banks.push(Arc::downgrade(bank));
    }

    fn live(&self) -> Vec<Arc<ExpertStreamBank>> {
        self.banks.iter().filter_map(Weak::upgrade).collect()
    }
}

pub fn set_usage_sidecar(path: PathBuf) {
    registry().lock().expect("registry lock").sidecar = Some(path);
}

pub fn total_resident_bytes() -> usize {
    registry()
        .lock()
        .expect("registry lock")
        .live()
        .iter()
        .map(|b| b.resident_bytes())
        .sum()
}

// ---------------------------------------------------------------------------
// Live tier adaptation: a pure heat-swap decision + decay, so
// the swap policy is testable in isolation from the I/O and locking around it.
// ---------------------------------------------------------------------------

/// Pick one pinned slot to replace with the hottest streamed expert, or `None` if no swap
/// clears the hysteresis margin. Pure and total: the caller owns all I/O and locking.
///
/// `heat[e]` is expert `e`'s session heat; `pinned` lists the currently pinned expert ids.
/// Heat-swap rule: coldest pinned vs hottest non-resident, admitted only
/// when `hot > cold + cold/4 + 4`. The `cold/4` (25%) margin stops ping-pong between two
/// near-equal experts; the `+4` covers tiny samples where the ratio alone is noisy. Returns
/// `(slot, hot_eid, gain)` where `slot` indexes `pinned` and `gain = hot_heat - cold_heat`.
fn tier_pick_swap(heat: &[u32], pinned: &[u32]) -> Option<(usize, u32, i64)> {
    if heat.is_empty() || pinned.is_empty() {
        return None;
    }
    // Coldest pinned slot (first minimum wins on ties, strict `<`).
    let cold = pinned
        .iter()
        .enumerate()
        .min_by_key(|&(_, &p)| heat[p as usize])
        .map(|(z, _)| z)
        .expect("pinned is non-empty");
    // Hottest non-resident expert (first maximum wins on ties, strict `>`).
    let mut hot: Option<usize> = None;
    let mut hot_heat = 0u32;
    for (e, &h) in heat.iter().enumerate() {
        let resident = pinned.iter().any(|&p| p as usize == e);
        if !resident && h > hot_heat {
            hot_heat = h;
            hot = Some(e);
        }
    }
    let hot = hot?;
    let cold_heat = heat[pinned[cold] as usize];
    if hot_heat <= cold_heat + (cold_heat >> 2) + 4 {
        return None;
    }
    Some((cold, hot as u32, hot_heat as i64 - cold_heat as i64))
}

/// Halve every expert's session heat (heat decay): recent routing keeps its lead,
/// stale heat fades toward zero so a once-hot expert eventually loses its pin.
fn tier_decay(heat: &mut [u32]) {
    for h in heat.iter_mut() {
        *h >>= 1;
    }
}

/// Tokens between [`repin_all`] passes (`--repin N`); `0`/unset disables live tier
/// adaptation, so the hot-set stays exactly as [`finalize`] pinned it. Read once.
pub fn repin_interval() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("STREAM_EXPERTS_REPIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// Adapt every live bank's hot-set to recent routing heat. No-op unless `STREAM_EXPERTS_REPIN`
/// is set. The engine calls this at turn boundaries every [`repin_interval`] tokens. Returns
/// the total number of swaps performed across all banks.
pub fn repin_all() -> usize {
    if repin_interval() == 0 {
        return 0;
    }
    // Snapshot the live banks and DROP the registry guard before iterating: repin() takes each
    // bank's own Mutex across up to REPIN_MAX_SWAPS blocking preads, so holding the global
    // registry lock across all of them would serialize every bank behind one. Same idiom as
    // finalize()/save_usage() below.
    let banks = registry().lock().expect("registry lock").live();
    banks
        .iter()
        .map(|b| b.repin(REPIN_MAX_SWAPS).unwrap_or(0))
        .sum()
}

// ---------------------------------------------------------------------------
// Async prefetch (router-lookahead): one shared I/O worker warms experts into the
// LRU ahead of the fetch that needs them, overlapping disk with compute.
// ---------------------------------------------------------------------------

/// Whether router-lookahead prefetch is on (`STREAM_EXPERTS_PREFETCH`, default OFF). Read once.
pub fn prefetch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("STREAM_EXPERTS_PREFETCH")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    })
}

struct PrefetchJob {
    bank: Weak<ExpertStreamBank>,
    eid: u32,
}

/// The single background readahead worker, started on first use. Bounded queue: `try_send`
/// drops a job when full (ring buffer: full = drop), so a saturated disk can
/// never back-pressure or block the compute thread. `Weak` keeps a queued job from pinning a
/// bank whose model has been dropped.
fn prefetcher() -> &'static SyncSender<PrefetchJob> {
    static P: OnceLock<SyncSender<PrefetchJob>> = OnceLock::new();
    P.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PrefetchJob>(256);
        std::thread::Builder::new()
            .name("stream-experts-prefetch".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    if let Some(bank) = job.bank.upgrade() {
                        let _ = bank.prefetch_resident(job.eid);
                    }
                }
            })
            .expect("spawn stream-experts prefetch worker");
        tx
    })
}

/// Size every bank's LRU cap from available RAM and pin the learned-hot experts. Call once after
/// the dense weights are resident and all banks are open.
pub fn finalize() {
    let banks = registry().lock().expect("registry lock").live();
    if banks.is_empty() {
        return;
    }
    let expert_bytes = banks
        .iter()
        .map(|b| b.expert_bytes)
        .max()
        .unwrap_or(1)
        .max(1);
    let n_banks = banks.len() as u64;

    // Explicit cache budget (`set_budget_bytes` / `--mem-budget`) sizes directly without
    // subtracting the 3.7 GB desktop reserve (so 256 MB / 512 MB / 2 GB caps work accurately).
    // Otherwise fall back to STREAM_EXPERTS_RAM_GB or live OS available memory.
    let explicit_budget = budget_bytes();
    let forced_gb = std::env::var("STREAM_EXPERTS_RAM_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|g| *g > 0.0);
    let max_experts = banks.iter().map(|b| b.n_experts).max().unwrap_or(1);
    let (avail, cap) = if let Some(bytes) = explicit_budget {
        let cap = compute_explicit_bank_cap(bytes, n_banks, expert_bytes, max_experts);
        (bytes, cap)
    } else {
        let avail = match forced_gb {
            Some(gb) => (gb * 1e9) as u64,
            None => mem_available_bytes(),
        };
        let cap = compute_bank_cap(
            avail,
            n_banks,
            expert_bytes,
            max_experts,
            cfg!(target_os = "ios") || no_page_cache(),
        );
        (avail, cap)
    };
    for b in &banks {
        b.set_cap(cap);
    }

    // Under tight explicit budgets (< 4 GiB) or `--no-page-cache`, pure LRU outperforms static
    // sidecar pinning across multi-prompt sessions.
    let skip_pin = no_page_cache() || explicit_budget.is_some_and(|b| b < 4 * 1024 * 1024 * 1024);
    let pinned = if skip_pin {
        0
    } else {
        load_and_pin(&banks, cap)
    };
    register_atexit_save();
    spawn_usage_saver();

    eprintln!(
        "[stream-experts] {} banks x {:.1} MB/expert; budget {:.1} GB -> cap {}/bank \
         (cache {:.1} GB), pinned {}",
        banks.len(),
        expert_bytes as f64 / 1e6,
        avail as f64 / 1e9,
        cap,
        (cap as u64 * n_banks * expert_bytes as u64) as f64 / 1e9,
        pinned,
    );
}

/// Pin each bank's hottest experts (up to `PIN_FRACTION * cap`) from the usage sidecar.
fn load_and_pin(banks: &[Arc<ExpertStreamBank>], cap: usize) -> usize {
    let sidecar = match registry().lock().expect("registry lock").sidecar.clone() {
        Some(p) if p.exists() => p,
        _ => return 0,
    };
    let text = match std::fs::read_to_string(&sidecar) {
        Ok(t) => t,
        Err(_) => return 0,
    };
    let mut by_name: HashMap<&str, Vec<(u32, u64)>> = HashMap::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(name), Some(eid), Some(cnt)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        if let (Ok(eid), Ok(cnt)) = (eid.parse::<u32>(), cnt.parse::<u64>()) {
            by_name.entry(name).or_default().push((eid, cnt));
        }
    }
    let pin_budget = ((cap as f64 * PIN_FRACTION) as usize).max(1);
    let mut pinned = 0usize;
    for b in banks {
        let Some(rows) = by_name.get(b.name.as_str()) else {
            continue;
        };
        let mut rows = rows.clone();
        // Descending by count. `Reverse` rather than swapping the operands, which is
        // what clippy's sort_by_key lint asks for and reads as the intent.
        rows.sort_by_key(|r| std::cmp::Reverse(r.1));
        for (eid, _) in rows.into_iter().take(pin_budget) {
            if eid as usize >= b.n_experts {
                continue;
            }
            if b.pin(eid).is_ok() {
                pinned += 1;
            }
        }
    }
    pinned
}

/// Persist this run's routing frequencies (merged with prior counts) for next-run pinning.
pub fn save_usage() -> Result<()> {
    let (banks, sidecar) = {
        let reg = registry().lock().expect("registry lock");
        (reg.live(), reg.sidecar.clone())
    };
    let Some(path) = sidecar else {
        return Ok(());
    };
    let mut merged: HashMap<(String, u32), u64> = HashMap::new();
    if let Ok(text) = std::fs::read_to_string(&path) {
        for line in text.lines() {
            let mut it = line.split_whitespace();
            if let (Some(name), Some(eid), Some(cnt)) = (it.next(), it.next(), it.next()) {
                if let (Ok(eid), Ok(cnt)) = (eid.parse::<u32>(), cnt.parse::<u64>()) {
                    *merged.entry((name.to_string(), eid)).or_default() += cnt;
                }
            }
        }
    }
    for b in &banks {
        for (eid, cnt) in b.usage_snapshot() {
            *merged.entry((b.name.clone(), eid)).or_default() += cnt;
        }
    }
    let mut out = String::new();
    for ((name, eid), cnt) in merged {
        out.push_str(&format!("{name} {eid} {cnt}\n"));
    }
    std::fs::write(&path, out)?;
    Ok(())
}

/// Persist usage on clean exit so the next run can pin. A SIGKILL won't fire it; a normal exit will.
/// This is the best-case path only -- see [`spawn_usage_saver`] for the one that actually runs.
fn register_atexit_save() {
    #[cfg(unix)]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            extern "C" fn on_exit() {
                let _ = save_usage();
            }
            unsafe {
                libc::atexit(on_exit);
            }
        });
    }
}

/// How often the learned routing histogram is checkpointed to the sidecar.
const USAGE_SAVE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

/// Checkpoint usage periodically, so the learned hot set survives however the process ends.
///
/// The cache only gets faster than cold if a *previous* run left a routing histogram to pin from, so
/// the histogram's durability is a property of the cache, not of the shutdown path. Registering an
/// `atexit` hook silently made it the latter: `atexit` fires on a clean return, and a served replica
/// is ended by a signal (SIGTERM/SIGKILL from an operator, a supervisor, or the OOM killer) --- so the
/// sidecar was never written, every run started cold, and the learning cache never learned. The
/// mechanism was present, correct, and unreachable.
///
/// A low-frequency checkpoint makes the signal durable against any ending, losing at most one
/// interval. It runs off the fetch path (no bank lock is held across the write, so it cannot deadlock
/// with `fetch`, and it adds nothing to the decode critical path): one ~MB merge-and-write per minute
/// against the GB/s of expert traffic that same minute is free.
fn spawn_usage_saver() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("expert-usage-saver".into())
            .spawn(|| loop {
                std::thread::sleep(USAGE_SAVE_INTERVAL);
                // No live banks (or no sidecar configured) makes this a no-op; keep polling so a
                // later model load is still covered by the same saver.
                let _ = save_usage();
            });
    });
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)?;
    Ok(())
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            crate::bail!("unexpected EOF reading streamed expert at offset {offset}");
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(all(not(unix), not(windows)))]
fn read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> Result<()> {
    crate::bail!("streaming experts require positional file reads (unix pread or windows seek_read)")
}

/// Compute per-bank LRU capacity for an explicit total expert-cache budget (bytes).
pub fn compute_explicit_bank_cap(
    budget_bytes: u64,
    n_banks: u64,
    expert_bytes: usize,
    max_experts: usize,
) -> usize {
    let denom = n_banks.max(1).saturating_mul((expert_bytes as u64).max(1));
    let cap = (budget_bytes / denom) as usize;
    cap.clamp(1, max_experts.max(1))
}

/// Compute per-bank LRU capacity from available RAM bytes.
fn compute_bank_cap(
    avail: u64,
    n_banks: u64,
    expert_bytes: usize,
    max_experts: usize,
    low_overhead_reserve: bool,
) -> usize {
    let budget = (avail as f64 * BUDGET_FRACTION) as u64;
    let slack = if low_overhead_reserve {
        IOS_PAGE_CACHE_RESERVE + IOS_ACTIVATION_RESERVE
    } else {
        PAGE_CACHE_RESERVE + ACTIVATION_RESERVE
    };
    let for_cache = budget.saturating_sub(slack);
    let denom = n_banks.max(1).saturating_mul((expert_bytes as u64).max(1));
    let cap = (for_cache / denom) as usize;
    cap.clamp(1, max_experts.max(1))
}

/// Configure OS page-cache bypass on streamed expert file descriptors (`F_NOCACHE` on iOS and when
/// `no_page_cache()` is active on macOS; Linux uses per-read `POSIX_FADV_DONTNEED` + `RANDOM`).
#[cfg(any(target_os = "ios", target_os = "macos"))]
fn configure_fd_nocache(file: &File) {
    use std::os::unix::io::AsRawFd;
    if cfg!(target_os = "ios") || no_page_cache() {
        unsafe {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
    }
}

#[cfg(target_os = "linux")]
fn configure_fd_nocache(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
    }
}

#[cfg(not(any(target_os = "ios", target_os = "macos", target_os = "linux")))]
fn configure_fd_nocache(_file: &File) {}

/// Drop the just-read file pages so the page cache stays bounded. Best-effort; no alignment needed.
/// Linux-only: iOS sets `F_NOCACHE` on open; macOS self-evicts page cache without Jetsam kills.
#[cfg(target_os = "linux")]
fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_dontneed(_file: &File, _offset: u64, _len: u64) {}

/// MemAvailable in bytes: `/proc/meminfo` on Linux, `os_proc_available_memory()` (Jetsam headroom)
/// on iOS, and a conservative fallback elsewhere.
fn mem_available_bytes() -> u64 {
    #[cfg(target_os = "ios")]
    {
        extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        let avail = unsafe { os_proc_available_memory() } as u64;
        if avail > 0 {
            return avail;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                    {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut mem: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let mut mib = [libc::CTL_HW, libc::HW_MEMSIZE];
        let rc = unsafe {
            libc::sysctl(
                mib.as_mut_ptr(),
                2,
                &mut mem as *mut u64 as *mut libc::c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && mem > 0 {
            return (mem as f64 * 0.60) as u64;
        }
    }
    static WARNED: AtomicU64 = AtomicU64::new(0);
    if WARNED.swap(1, Ordering::Relaxed) == 0 {
        eprintln!("[stream-experts] MemAvailable unreadable; assuming 8 GB free");
    }
    8_000_000_000
}

#[cfg(test)]
mod tests {
    use super::{compute_bank_cap, tier_decay, tier_pick_swap, REPIN_MAX_SWAPS};

    /// Apply the swap policy to a pinned set exactly as `repin` does (cold slot -> hot expert),
    /// minus the disk I/O, so we can assert on convergence and the swap cap in isolation.
    // `&mut [u32]`, not `&mut Vec<u32>`: this only writes through an index and
    // hands the buffer to tier_pick_swap, which already takes `&[u32]`. It never
    // grows or shrinks, so requiring a Vec asked callers for a capability the
    // body does not use (clippy::ptr_arg). Call sites are unchanged — `&mut vec`
    // derefs to `&mut [_]`.
    fn simulate(heat: &[u32], pinned: &mut [u32], max_swaps: usize) -> usize {
        let mut swaps = 0;
        while swaps < max_swaps {
            match tier_pick_swap(heat, pinned) {
                Some((slot, hot, _gain)) => {
                    pinned[slot] = hot;
                    swaps += 1;
                }
                None => break,
            }
        }
        swaps
    }

    #[test]
    fn swaps_coldest_pinned_for_hottest_streamed() {
        // heat: e0=100, e1=5 (pinned, cold), e2=200 (streamed, hot), e3=50.
        let heat = [100, 5, 200, 50];
        let pinned = [0, 1];
        let (slot, hot, gain) = tier_pick_swap(&heat, &pinned).expect("beneficial swap");
        assert_eq!(slot, 1, "coldest pinned is at slot 1 (eid 1)");
        assert_eq!(hot, 2, "hottest streamed is eid 2");
        assert_eq!(gain, 195, "gain is hot_heat - cold_heat = 200 - 5");
    }

    #[test]
    fn hysteresis_blocks_near_equal_experts() {
        // Cold pinned heat 100 -> threshold 100 + 25 + 4 = 129; a streamed expert at 110 is
        // hotter but inside the margin, so no swap (no ping-pong on noise).
        let heat = [100, 100, 110];
        let pinned = [0, 1];
        assert!(tier_pick_swap(&heat, &pinned).is_none());
    }

    #[test]
    fn hysteresis_margin_is_exclusive_at_the_boundary() {
        // cold_heat 100 -> threshold = 100 + (100>>2=25) + 4 = 129.
        assert!(
            tier_pick_swap(&[100, 100, 129], &[0, 1]).is_none(),
            "equal to the threshold must not swap"
        );
        let (slot, hot, gain) =
            tier_pick_swap(&[100, 100, 130], &[0, 1]).expect("one over the threshold swaps");
        assert_eq!((slot, hot, gain), (0, 2, 30));
    }

    #[test]
    fn no_swap_when_every_expert_is_already_pinned() {
        assert!(tier_pick_swap(&[10, 20], &[0, 1]).is_none());
    }

    #[test]
    fn empty_inputs_are_safe() {
        assert!(tier_pick_swap(&[], &[]).is_none());
        assert!(tier_pick_swap(&[1, 2, 3], &[]).is_none());
        assert!(tier_pick_swap(&[], &[0, 1]).is_none());
    }

    #[test]
    fn picks_the_coldest_slot_and_hottest_candidate_among_many() {
        // pinned e0=50, e2=30 (cold), e4=80; streamed e1=10, e3=200 (hot), e5=5.
        let heat = [50, 10, 30, 200, 80, 5];
        let pinned = [0, 2, 4];
        let (slot, hot, gain) = tier_pick_swap(&heat, &pinned).expect("swap");
        assert_eq!(slot, 1, "eid 2 (heat 30) is the coldest pinned, at slot 1");
        assert_eq!(hot, 3, "eid 3 (heat 200) is the hottest streamed");
        assert_eq!(gain, 170);
    }

    #[test]
    fn decay_halves_every_expert() {
        let mut heat = [10, 3, 0, 255, 1];
        tier_decay(&mut heat);
        assert_eq!(heat, [5, 1, 0, 127, 0]);
    }

    #[test]
    fn repeated_swaps_converge_then_stop_under_hysteresis() {
        // Two genuinely hot streamed experts (100, 90) displace two cold pins (5, 4); once both
        // hot experts are pinned the margin blocks further churn well under the swap cap.
        let heat = [100, 90, 5, 4];
        let mut pinned = vec![2, 3];
        let swaps = simulate(&heat, &mut pinned, REPIN_MAX_SWAPS);
        assert_eq!(swaps, 2, "exactly the two hot experts get pinned");
        pinned.sort_unstable();
        assert_eq!(
            pinned,
            vec![0, 1],
            "hot-set converged to the two hottest experts"
        );
        // A second pass over the same (now settled) heat is a no-op: stable, no ping-pong.
        assert_eq!(simulate(&heat, &mut pinned, REPIN_MAX_SWAPS), 0);
    }

    #[test]
    fn one_dominant_expert_settles_after_a_single_swap() {
        // A lone hot streamed expert takes one cold slot, then hysteresis stops the pass -- the
        // other pinned experts are far enough ahead of the remaining stream to stay put.
        let heat = [50, 10, 30, 200, 80, 5];
        let mut pinned = vec![0, 2, 4];
        assert_eq!(simulate(&heat, &mut pinned, REPIN_MAX_SWAPS), 1);
        pinned.sort_unstable();
        assert_eq!(pinned, vec![0, 3, 4]);
    }

    #[test]
    fn ios_jetsam_budget_sizes_real_lru_cap() {
        // 8 GB iPhone with 3.5 GB Jetsam headroom (`os_proc_available_memory()`), 60 banks x 2 MB.
        // Desktop reserves (3.7 GB) would wipe out the entire budget and clamp to cap=1; iOS
        // reserves (0 page cache with F_NOCACHE + 384 MB activations) size a 22-expert/bank LRU.
        let avail = 3_500_000_000u64;
        assert_eq!(compute_bank_cap(avail, 60, 2_000_000, 128, false), 1);
        let ios_cap = compute_bank_cap(avail, 60, 2_000_000, 128, true);
        assert_eq!(ios_cap, 22);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn stream_bank_indexed_moe_forward_direct_metal_matches_cpu() -> crate::Result<()> {
        let Ok(metal_dev) = crate::Device::new_metal(0) else {
            return Ok(());
        };
        let (n_experts, n_out, k_in) = (4usize, 32usize, 64usize);
        let dtype = super::GgmlDType::Q4_0;
        let expert_elems = n_out * k_in;
        let mut all_bytes = Vec::new();
        for e in 0..n_experts {
            let vals: Vec<f32> = (0..expert_elems)
                .map(|i| (((i * 13 + e * 29 + 7) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let t = crate::Tensor::from_vec(vals, (n_out, k_in), &crate::Device::Cpu)?;
            let qt = super::super::QTensor::quantize(&t, dtype)?;
            all_bytes.extend_from_slice(&qt.data()?);
        }
        let expert_bytes = all_bytes.len() / n_experts;
        let tmp_path = std::env::temp_dir().join(format!(
            "hanzo_ml_stream_metal_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &all_bytes)?;

        let bank = super::ExpertStreamBank::open(
            "blk.0.ffn_gate_exps".into(),
            &tmp_path,
            0,
            expert_bytes,
            n_experts,
            dtype,
            n_out,
            k_in,
        )?;
        bank.set_cap(2);

        let stream_qt = super::super::QTensor::new(
            super::super::QStorage::Stream(bank),
            vec![n_experts, n_out, k_in],
        )?;
        let metal_resident_qt = super::super::QTensor::new(
            super::super::QStorage::from_data(
                std::borrow::Cow::Borrowed(&all_bytes),
                &metal_dev,
                dtype,
            )?,
            vec![n_experts, n_out, k_in],
        )?;
        let cpu_qt = super::super::QTensor::new(
            super::super::QStorage::from_data(
                std::borrow::Cow::Owned(all_bytes),
                &crate::Device::Cpu,
                dtype,
            )?,
            vec![n_experts, n_out, k_in],
        )?;

        let x_vals: Vec<f32> = (0..2 * k_in)
            .map(|i| (((i * 17 + 3) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let x_cpu = crate::Tensor::from_vec(x_vals.clone(), (2, 1, k_in), &crate::Device::Cpu)?;
        let ids_cpu = crate::Tensor::from_vec(vec![3u32, 1, 0, 2], (2, 2), &crate::Device::Cpu)?;
        let x_metal = x_cpu.to_device(&metal_dev)?;
        let ids_metal = ids_cpu.to_device(&metal_dev)?;

        let y_cpu = cpu_qt.indexed_moe_forward(&x_cpu, &ids_cpu)?;
        let y_metal_res = metal_resident_qt
            .indexed_moe_forward(&x_metal, &ids_metal)?
            .to_device(&crate::Device::Cpu)?;
        let y_metal_stream = stream_qt
            .indexed_moe_forward(&x_metal, &ids_metal)?
            .to_device(&crate::Device::Cpu)?;

        let _ = std::fs::remove_file(&tmp_path);
        let diff_vs_resident = (&y_metal_res - &y_metal_stream)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let diff_vs_cpu = (&y_cpu - &y_metal_stream)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff_vs_resident < 1e-5,
            "QStorage::Stream on Metal must match resident QStorage::Metal: diff={diff_vs_resident}"
        );
        assert!(
            diff_vs_cpu < 5e-2,
            "QStorage::Stream on Metal diverged from CPU: diff={diff_vs_cpu}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod low_mem_tests {
    use super::{compute_explicit_bank_cap, ExpertStreamBank, GgmlDType};
    use std::io::Write;

    #[test]
    fn explicit_budget_sizes_tight_caches_without_desktop_reserve() {
        let cap_256m = compute_explicit_bank_cap(256 * 1024 * 1024, 123, 262_144, 256);
        assert_eq!(cap_256m, 8);
        let cap_2g = compute_explicit_bank_cap(2 * 1024 * 1024 * 1024, 123, 262_144, 256);
        assert_eq!(cap_2g, 66);
    }

    #[test]
    fn low_memory_profiles_cover_mobile_console_handheld_desktop() {
        use super::LowMemoryProfile;
        assert!(LowMemoryProfile::Ultra.streams_experts());
        assert_eq!(LowMemoryProfile::Ultra.default_budget_bytes(), Some(256 * 1024 * 1024));
        assert!(LowMemoryProfile::Ultra.default_no_page_cache());
        assert!(LowMemoryProfile::Mobile.streams_experts());
        assert_eq!(LowMemoryProfile::Mobile.default_budget_bytes(), Some(1024 * 1024 * 1024));
        assert!(LowMemoryProfile::Laptop.streams_experts());
        assert!(LowMemoryProfile::Laptop.default_no_page_cache());
        assert!(LowMemoryProfile::Workstation.default_no_page_cache());
        assert!(!LowMemoryProfile::Console.streams_experts());
        assert_eq!(LowMemoryProfile::Console.recommended_prefill_chunk(), Some(1024));
        assert!(!LowMemoryProfile::Handheld.streams_experts());
        assert_eq!(LowMemoryProfile::Handheld.recommended_prefill_chunk(), Some(2048));
        assert_eq!(LowMemoryProfile::parse("ultra").unwrap(), LowMemoryProfile::Ultra);
        assert_eq!(LowMemoryProfile::parse("2g").unwrap(), LowMemoryProfile::Laptop);
        assert_eq!(LowMemoryProfile::parse("8g").unwrap(), LowMemoryProfile::Workstation);
        assert_eq!(LowMemoryProfile::parse("workstation").unwrap(), LowMemoryProfile::Workstation);
        assert_eq!(LowMemoryProfile::Laptop.default_budget_bytes(), Some(2 * 1024 * 1024 * 1024));
        assert_eq!(LowMemoryProfile::Workstation.default_budget_bytes(), Some(8 * 1024 * 1024 * 1024));
        assert!(LowMemoryProfile::Laptop.default_no_page_cache());
        assert!(LowMemoryProfile::Workstation.default_no_page_cache());
        // Verify bank caps for a 40-layer MoE with 2.4 MiB experts scale linearly across 2 GB and 8 GB caches
        let cap_2g = compute_explicit_bank_cap(2 * 1024 * 1024 * 1024, 40, 2_400_000, 256);
        let cap_8g = compute_explicit_bank_cap(8 * 1024 * 1024 * 1024, 40, 2_400_000, 256);
        assert!(cap_2g >= 16 && cap_2g < cap_8g && cap_8g <= 256);
        assert_eq!(LowMemoryProfile::parse("console").unwrap(), LowMemoryProfile::Console);
        assert_eq!(LowMemoryProfile::parse("handheld").unwrap(), LowMemoryProfile::Handheld);
        assert!(LowMemoryProfile::parse("invalid").is_err());
    }

    #[test]
    fn fetch_batch_reads_concurrently_and_demote_prioritizes_tail_eviction() -> crate::Result<()> {
        let path = std::env::temp_dir().join(format!(
            "hanzo_expert_stream_test_{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path)?;
            for eid in 0u8..8 {
                f.write_all(&[eid; 64])?;
            }
        }
        let bank = ExpertStreamBank::open(
            "blk.0.ffn_gate_exps.weight".into(),
            &path,
            0,
            64,
            8,
            GgmlDType::PQ2_0,
            4,
            128,
        )?;
        bank.set_cap(4);

        let batch = bank.fetch_batch(&[0, 1, 2, 2, 3])?;
        assert_eq!(batch.len(), 4);
        for eid in 0u32..4 {
            assert_eq!(batch[&eid].as_ref(), &[eid as u8; 64]);
        }

        bank.demote(&[0, 1]);
        let _ = bank.fetch(4)?;
        let _ = bank.fetch(5)?;
        let st = bank.inner.lock().unwrap();
        assert!(st.lru.contains_key(&2), "tail expert 2 must stay warm");
        assert!(st.lru.contains_key(&3), "tail expert 3 must stay warm");
        assert!(!st.lru.contains_key(&0), "demoted expert 0 should evict");
        assert!(!st.lru.contains_key(&1), "demoted expert 1 should evict");
        drop(st);
        let _ = std::fs::remove_file(&path);
        Ok(())
    }
}
