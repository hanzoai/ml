//! Event-driven XDG TSV autotune cache and fluent [`Tuned`] / [`Tuner`] API.
//!
//! Backwards-compatible with `(device, op, key)` while supporting `(hw_fp, op, shape_class)` keys
//! from [`crate::discovery::HwDiscovery`] so driver/silicon/kernel upgrades auto-invalidate cleanly.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::discovery::HwDiscovery;
use crate::prelude::{ComputeClient, Runtime};
use crate::tune::schedules::{ScheduleSpace, ShapeClass};

/// One named schedule of an op. `f(iters)` launches the schedule `iters` times (after a fixed warmup)
/// and returns `(output, mean_ms_per_dispatch)` — the crate's `*_bench` contract. Timing uses many
/// iters; producing an output on a cache hit uses one.
pub struct Variant<'a, T> {
    /// Human-readable schedule name (e.g. `"b64_v4"`). Stable — it is the on-disk cache value.
    pub name: &'static str,
    f: Box<dyn Fn(usize) -> (T, f64) + 'a>,
}

impl<'a, T> Variant<'a, T> {
    /// Build a variant from its name and a `|iters| -> (output, ms)` launcher.
    pub fn new(name: &'static str, f: impl Fn(usize) -> (T, f64) + 'a) -> Self {
        Variant {
            name,
            f: Box::new(f),
        }
    }
}

/// The outcome of a tuned run: the winning output plus enough evidence to see the mechanism work.
#[derive(Debug)]
pub struct Pick<T> {
    /// The winning variant's output.
    pub output: T,
    /// The winning variant's name.
    pub winner: String,
    /// `true` if the winner came from the cache (in-memory or disk); `false` if this call tuned.
    pub from_cache: bool,
    /// How many variants were benchmarked on this call: `N` on a miss, `0` on a hit.
    pub benched: usize,
    /// `(name, ms)` for every variant benchmarked (empty on a cache hit). Sorted fastest-first.
    pub timings: Vec<(String, f64)>,
}

/// Number of timed iterations per variant during tuning. Warmup is handled inside each `*_bench`.
pub(crate) const TUNE_ITERS: usize = 25;

#[derive(Default)]
struct Inner {
    /// `(device_or_hw_fp, op, key) -> winner name`.
    winners: HashMap<(String, String, String), String>,
    /// Devices/fingerprints whose on-disk file has already been merged into `winners` (load-once).
    loaded: HashSet<String>,
}

/// The autotune cache: an in-memory winner map backed by a per-device/per-`hw_fp` file under
/// `cache_root` (`<cache_root>/hanzo-kernel/autotune/<device_or_hw_fp>.tsv`).
pub struct Tuner {
    cache_root: PathBuf,
    inner: Mutex<Inner>,
}

impl Tuner {
    /// A tuner rooted at `cache_root` (the parent of `hanzo-kernel/autotune/`).
    pub fn new(cache_root: impl Into<PathBuf>) -> Self {
        Tuner {
            cache_root: cache_root.into(),
            inner: Mutex::new(Inner::default()),
        }
    }

    /// The on-disk file for a device or `hw_fp`'s winners.
    pub(crate) fn device_file(&self, device: &str) -> PathBuf {
        self.cache_root
            .join("hanzo-kernel")
            .join("autotune")
            .join(format!("{}.tsv", sanitize(device)))
    }

    /// Select (and cache) the fastest variant for `(device, op, key)`.
    ///
    /// Cache hit: launch ONLY the winner once (to produce its output); the losers are never launched.
    /// Cache miss: launch every variant `TUNE_ITERS` times, keep the fastest, persist it, and return
    /// its already-computed output (no redundant re-run of the winner).
    pub fn select<T>(
        &self,
        device: &str,
        op: &str,
        key: &str,
        variants: Vec<Variant<'_, T>>,
    ) -> Pick<T> {
        assert!(
            !variants.is_empty(),
            "tune::select needs at least one variant"
        );
        self.ensure_loaded(device);

        let ck = (device.to_string(), op.to_string(), key.to_string());
        let cached = self
            .inner
            .lock()
            .expect("tuner cache poisoned")
            .winners
            .get(&ck)
            .cloned();

        if let Some(winner) = cached {
            if let Some(v) = variants.iter().find(|v| v.name == winner) {
                let (output, _ms) = (v.f)(1);
                return Pick {
                    output,
                    winner,
                    from_cache: true,
                    benched: 0,
                    timings: Vec::new(),
                };
            }
        }

        let mut timings: Vec<(String, f64)> = Vec::with_capacity(variants.len());
        let mut best: Option<(usize, f64)> = None;
        let mut outputs: Vec<Option<T>> = Vec::with_capacity(variants.len());
        for (i, v) in variants.iter().enumerate() {
            let (out, ms) = (v.f)(TUNE_ITERS);
            timings.push((v.name.to_string(), ms));
            outputs.push(Some(out));
            if best.map(|(_, bms)| ms < bms).unwrap_or(true) {
                best = Some((i, ms));
            }
        }
        let (bi, _) = best.expect("at least one variant timed");
        let winner = variants[bi].name.to_string();
        let output = outputs[bi].take().expect("winner output present");

        self.record(device, op, key, &winner);
        timings.sort_by(|a, b| a.1.total_cmp(&b.1));
        Pick {
            output,
            winner,
            from_cache: false,
            benched: variants.len(),
            timings,
        }
    }

    /// Select (and cache) keyed by `(hw_fp, op, shape.cache_key())` in the XDG TSV cache.
    pub fn select_for_hw<T>(
        &self,
        hw_fp: &str,
        op: &str,
        shape: &ShapeClass,
        variants: Vec<Variant<'_, T>>,
    ) -> Pick<T> {
        let key = shape.cache_key();
        self.select(hw_fp, op, &key, variants)
    }

    /// Physics-pruned selection keyed by `(discovery.hw_fp, op, shape.cache_key())`: filters
    /// `variants` down to survivors admitted by `space.pruned_candidates(...)` before timing.
    pub fn select_pruned_for_hw<T>(
        &self,
        discovery: &HwDiscovery,
        op: &str,
        shape: &ShapeClass,
        space: &ScheduleSpace,
        variants: Vec<Variant<'_, T>>,
    ) -> Pick<T> {
        let allowed: HashSet<String> = space
            .pruned_candidates(&discovery.capabilities, &discovery.physics)
            .into_iter()
            .map(|c| c.name)
            .collect();
        let mut filtered: Vec<Variant<'_, T>> = Vec::new();
        let mut fallback: Vec<Variant<'_, T>> = Vec::new();
        for v in variants {
            if allowed.contains(v.name) {
                filtered.push(v);
            } else {
                fallback.push(v);
            }
        }
        let chosen = if filtered.is_empty() {
            fallback
        } else {
            filtered
        };
        self.select_for_hw(&discovery.hw_fp, op, shape, chosen)
    }

    /// Merge a device's on-disk winners into memory exactly once.
    fn ensure_loaded(&self, device: &str) {
        {
            let inner = self.inner.lock().expect("tuner cache poisoned");
            if inner.loaded.contains(device) {
                return;
            }
        }
        let entries = read_device_file(&self.device_file(device));
        let mut inner = self.inner.lock().expect("tuner cache poisoned");
        for (op, key, winner) in entries {
            inner.winners.insert((device.to_string(), op, key), winner);
        }
        inner.loaded.insert(device.to_string());
    }

    /// Record `winner` for `(device, op, key)` in memory and on disk.
    pub fn record(&self, device: &str, op: &str, key: &str, winner: &str) {
        {
            let mut inner = self.inner.lock().expect("tuner cache poisoned");
            inner.winners.insert(
                (device.to_string(), op.to_string(), key.to_string()),
                winner.to_string(),
            );
        }
        append_device_file(&self.device_file(device), op, key, winner);
    }

    /// Record a winner keyed by `(hw_fp, op, shape.cache_key())`.
    pub fn record_for_hw(&self, hw_fp: &str, op: &str, shape: &ShapeClass, winner: &str) {
        let key = shape.cache_key();
        self.record(hw_fp, op, &key, winner);
    }

    /// Winner currently cached for `(device, op, key)`, if any (after loading disk).
    pub fn cached_winner(&self, device: &str, op: &str, key: &str) -> Option<String> {
        self.ensure_loaded(device);
        self.inner
            .lock()
            .expect("tuner cache poisoned")
            .winners
            .get(&(device.to_string(), op.to_string(), key.to_string()))
            .cloned()
    }

    /// Winner currently cached for `(hw_fp, op, shape.cache_key())`, if any.
    pub fn cached_winner_for_hw(
        &self,
        hw_fp: &str,
        op: &str,
        shape: &ShapeClass,
    ) -> Option<String> {
        let key = shape.cache_key();
        self.cached_winner(hw_fp, op, &key)
    }
}

/// The process-wide default tuner, rooted at the XDG cache dir. Used by [`Tuned::run`].
pub fn global() -> &'static Tuner {
    static G: OnceLock<Tuner> = OnceLock::new();
    G.get_or_init(|| Tuner::new(xdg_cache_dir()))
}

/// `$XDG_CACHE_HOME`, else `$HOME/.cache`, else the current dir.
pub fn xdg_cache_dir() -> PathBuf {
    if let Some(x) = std::env::var_os("XDG_CACHE_HOME") {
        if !x.is_empty() {
            return PathBuf::from(x);
        }
    }
    if let Some(h) = std::env::var_os("HOME") {
        if !h.is_empty() {
            return PathBuf::from(h).join(".cache");
        }
    }
    PathBuf::from(".")
}

/// Backend identifier for `R` (the last `::` segment of its type name, e.g. `"CpuRuntime"`).
pub fn device_id<R: Runtime>(_client: &ComputeClient<R>) -> String {
    let name = std::any::type_name::<R>();
    name.rsplit("::").next().unwrap_or(name).to_string()
}

pub(crate) fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn cell(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c == '\t' || c == '\n' || c == '\r' {
                ' '
            } else {
                c
            }
        })
        .collect()
}

pub(crate) fn read_device_file(path: &Path) -> Vec<(String, String, String)> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut map: HashMap<(String, String), String> = HashMap::new();
    for line in text.lines() {
        let mut it = line.splitn(3, '\t');
        if let (Some(op), Some(key), Some(winner)) = (it.next(), it.next(), it.next()) {
            map.insert((op.to_string(), key.to_string()), winner.to_string());
        }
    }
    map.into_iter()
        .map(|((op, key), winner)| (op, key, winner))
        .collect()
}

pub(crate) fn append_device_file(path: &Path, op: &str, key: &str, winner: &str) {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "{}\t{}\t{}", cell(op), cell(key), cell(winner));
    }
}

/// Fluent builder for a tuned op: collect variants for one `(op, shape-key)`, then `run`.
pub struct Tuned<'a, T> {
    op: &'static str,
    key: String,
    variants: Vec<Variant<'a, T>>,
}

impl<'a, T> Tuned<'a, T> {
    /// Start a variant set for op `op` at shape-class `key`.
    pub fn new(op: &'static str, key: impl Into<String>) -> Self {
        Tuned {
            op,
            key: key.into(),
            variants: Vec::new(),
        }
    }

    /// Add a named schedule variant. `f(iters) -> (output, ms)` is the crate's `*_bench` shape.
    pub fn variant(mut self, name: &'static str, f: impl Fn(usize) -> (T, f64) + 'a) -> Self {
        self.variants.push(Variant::new(name, f));
        self
    }

    /// Filter variants down to a physics-pruned allow-list (preserving all variants if none match).
    pub fn prune_to(mut self, allowed_names: &[&str]) -> Self {
        let set: HashSet<&str> = allowed_names.iter().copied().collect();
        if self.variants.iter().any(|v| set.contains(v.name)) {
            self.variants.retain(|v| set.contains(v.name));
        }
        self
    }

    /// Tune (or read the cache) on an explicit tuner + device, returning the full [`Pick`].
    pub fn pick_with(self, tuner: &Tuner, device: &str) -> Pick<T> {
        tuner.select(device, self.op, &self.key, self.variants)
    }

    /// Tune (or read the cache) on an explicit tuner keyed by `discovery.hw_fp`.
    pub fn pick_with_hw(self, tuner: &Tuner, discovery: &HwDiscovery) -> Pick<T> {
        tuner.select(&discovery.hw_fp, self.op, &self.key, self.variants)
    }

    /// Tune (or read the cache) via the process-wide XDG tuner, keyed by `client`'s backend.
    pub fn pick<R: Runtime>(self, client: &ComputeClient<R>) -> Pick<T> {
        let device = device_id::<R>(client);
        self.pick_with(global(), &device)
    }

    /// Tune (or read the cache) via the process-wide XDG tuner and return just the winning output.
    pub fn run<R: Runtime>(self, client: &ComputeClient<R>) -> T {
        self.pick(client).output
    }
}
