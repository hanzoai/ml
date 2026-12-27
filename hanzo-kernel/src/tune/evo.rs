//! Evolutionary search over a [`Space`] of comptime schedules with multi-fidelity [`Evaluator`].

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use crate::tune::cache::{Tuner, TUNE_ITERS};

/// Seeded xorshift64* PRNG. Deterministic and self-contained — a hunt keyed by a seed reproduces
/// exactly.
pub struct Rng(u64);

impl Rng {
    /// Seed the generator. The state is forced nonzero (xorshift's one fixed point).
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E3779B97F4A7C15 | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// Uniform integer in `[0, n)`. Requires `n > 0`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    /// A coin that comes up `true` with probability `p` in `[0, 1]`.
    pub fn chance(&mut self, p: f64) -> bool {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) < p
    }
}

/// One search parameter: a name and its allowed discrete values (the alphabet a gene mutates over).
pub struct Param {
    /// Parameter name, e.g. `"NWARP"`. Appears in [`Config::name`] and the deny-list.
    pub name: &'static str,
    /// The finite set of legal values (the gene alphabet).
    pub values: Vec<i64>,
}

/// A point in the [`Space`]: one chosen value per parameter, in Space order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Config {
    vals: Vec<i64>,
}

impl Config {
    /// The value chosen for `name` (panics if `name` is not a parameter of `space`).
    pub fn get(&self, space: &Space, name: &str) -> i64 {
        let i = space
            .index(name)
            .unwrap_or_else(|| panic!("no param `{name}` in space"));
        self.vals[i]
    }
    /// Canonical name `"P1=v1,P2=v2,..."` in Space order.
    pub fn name(&self, space: &Space) -> String {
        space
            .params
            .iter()
            .zip(&self.vals)
            .map(|(p, v)| format!("{}={}", p.name, v))
            .collect::<Vec<_>>()
            .join(",")
    }
}

type Constraint = Box<dyn Fn(&Config, &Space) -> bool>;

/// The search domain: named parameters, hard feasibility constraints, and negative priors (deny-list).
#[derive(Default)]
pub struct Space {
    params: Vec<Param>,
    constraints: Vec<Constraint>,
    denies: Vec<Vec<(&'static str, i64)>>,
}

impl Space {
    /// An empty space. Add parameters, constraints and priors fluently.
    pub fn new() -> Self {
        Space::default()
    }

    /// Add a parameter and its discrete value set.
    pub fn param(mut self, name: &'static str, values: impl IntoIterator<Item = i64>) -> Self {
        self.params.push(Param {
            name,
            values: values.into_iter().collect(),
        });
        self
    }

    /// Add a hard feasibility constraint. A config is infeasible if any constraint returns `false`.
    pub fn constraint(mut self, f: impl Fn(&Config, &Space) -> bool + 'static) -> Self {
        self.constraints.push(Box::new(f));
        self
    }

    /// Add a negative prior: a partial assignment whose full match denies a config.
    pub fn deny(mut self, subspace: impl IntoIterator<Item = (&'static str, i64)>) -> Self {
        self.denies.push(subspace.into_iter().collect());
        self
    }

    /// Number of parameters.
    pub fn arity(&self) -> usize {
        self.params.len()
    }

    fn index(&self, name: &str) -> Option<usize> {
        self.params.iter().position(|p| p.name == name)
    }

    /// Build a config from a full set of named assignments (every parameter must appear once).
    pub fn config(&self, assignments: &[(&str, i64)]) -> Config {
        let mut vals = vec![i64::MIN; self.params.len()];
        let mut set = vec![false; self.params.len()];
        for (name, v) in assignments {
            let i = self
                .index(name)
                .unwrap_or_else(|| panic!("no param `{name}`"));
            vals[i] = *v;
            set[i] = true;
        }
        assert!(
            set.iter().all(|&b| b),
            "config() must assign every parameter"
        );
        Config { vals }
    }

    /// Parse a [`Config::name`] back into a config, validating names and value domains.
    pub fn parse(&self, name: &str) -> Option<Config> {
        let mut vals = vec![i64::MIN; self.params.len()];
        let mut set = vec![false; self.params.len()];
        for tok in name.split(',') {
            let (k, v) = tok.split_once('=')?;
            let i = self.index(k)?;
            let v: i64 = v.parse().ok()?;
            if !self.params[i].values.contains(&v) {
                return None;
            }
            vals[i] = v;
            set[i] = true;
        }
        if !set.iter().all(|&b| b) {
            return None;
        }
        Some(Config { vals })
    }

    /// Is `c` denied by a negative prior?
    pub fn denied(&self, c: &Config) -> bool {
        self.denies.iter().any(|entry| {
            entry
                .iter()
                .all(|(name, val)| self.index(name).is_some_and(|i| c.vals[i] == *val))
        })
    }

    /// Is `c` admissible? In-domain values, not denied, all constraints satisfied.
    pub fn feasible(&self, c: &Config) -> bool {
        if c.vals.len() != self.params.len() {
            return false;
        }
        if !self
            .params
            .iter()
            .zip(&c.vals)
            .all(|(p, v)| p.values.contains(v))
        {
            return false;
        }
        if self.denied(c) {
            return false;
        }
        self.constraints.iter().all(|f| f(c, self))
    }

    /// Every admissible config, by cartesian product then feasibility filter.
    pub fn enumerate(&self) -> Vec<Config> {
        let mut out = vec![Config {
            vals: Vec::with_capacity(self.params.len()),
        }];
        for p in &self.params {
            let mut next = Vec::with_capacity(out.len() * p.values.len());
            for base in &out {
                for &v in &p.values {
                    let mut vals = base.vals.clone();
                    vals.push(v);
                    next.push(Config { vals });
                }
            }
            out = next;
        }
        out.retain(|c| self.feasible(c));
        out
    }

    /// Draw one uniformly-random config and accept it only if admissible; up to `tries` attempts.
    pub fn random(&self, rng: &mut Rng, tries: usize) -> Option<Config> {
        for _ in 0..tries {
            let vals = self
                .params
                .iter()
                .map(|p| p.values[rng.below(p.values.len())])
                .collect();
            let c = Config { vals };
            if self.feasible(&c) {
                return Some(c);
            }
        }
        None
    }
}

/// The verdict of the free static tier: admit this config to GPU timing, or reject it with a reason.
#[derive(Clone, Debug)]
pub enum Verdict {
    Pass,
    Reject(String),
}

/// A two-tier (multi-fidelity) fitness function over a [`Space`].
///
/// `static_check` is the free tier (compile / VGPR / LDS feasibility check); `measure` is the
/// expensive deployment-regime timing tier (cold-weight-streamed past LLC).
pub trait Evaluator {
    fn static_check(&self, cfg: &Config) -> Verdict;
    fn measure(&self, cfg: &Config, iters: usize) -> f64;
}

#[derive(Clone)]
struct Cell {
    fitness: f64,
    ms: Option<f64>,
    reason: Option<String>,
}

/// The outcome of a hunt: the winner plus the full evidence trail.
#[derive(Debug)]
pub struct EvoReport {
    pub best: Config,
    pub best_name: String,
    pub best_ms: f64,
    pub measured: Vec<(String, f64)>,
    pub rejected: Vec<(String, String)>,
    pub evaluated: usize,
    pub generations: usize,
}

/// An evolutionary hunt over a [`Space`]: population, tournament selection, uniform crossover, point
/// mutation, elitism, and deduplicated memoization.
pub struct Evolution {
    pop: usize,
    generations: usize,
    tournament: usize,
    mutation: f64,
    elitism: usize,
    measure_iters: usize,
    seeds: Vec<Config>,
}

impl Default for Evolution {
    fn default() -> Self {
        Evolution {
            pop: 16,
            generations: 8,
            tournament: 3,
            mutation: 0.25,
            elitism: 2,
            measure_iters: TUNE_ITERS,
            seeds: Vec::new(),
        }
    }
}

impl Evolution {
    pub fn new() -> Self {
        Evolution::default()
    }
    pub fn population(mut self, n: usize) -> Self {
        self.pop = n.max(1);
        self
    }
    pub fn generations(mut self, n: usize) -> Self {
        self.generations = n;
        self
    }
    pub fn tournament(mut self, k: usize) -> Self {
        self.tournament = k.max(1);
        self
    }
    pub fn mutation(mut self, p: f64) -> Self {
        self.mutation = p.clamp(0.0, 1.0);
        self
    }
    pub fn elitism(mut self, k: usize) -> Self {
        self.elitism = k;
        self
    }
    pub fn measure_iters(mut self, n: usize) -> Self {
        self.measure_iters = n;
        self
    }
    pub fn seed_config(mut self, c: Config) -> Self {
        self.seeds.push(c);
        self
    }

    fn cmp_fit(
        space: &Space,
        memo: &HashMap<Config, Cell>,
        a: &Config,
        b: &Config,
    ) -> std::cmp::Ordering {
        let fa = memo[a].fitness;
        let fb = memo[b].fitness;
        fa.total_cmp(&fb)
            .then_with(|| a.name(space).cmp(&b.name(space)))
    }

    fn evaluate<E: Evaluator>(
        &self,
        eval: &E,
        c: &Config,
        memo: &mut HashMap<Config, Cell>,
        order: &mut Vec<Config>,
    ) -> f64 {
        if let Some(cell) = memo.get(c) {
            return cell.fitness;
        }
        let cell = match eval.static_check(c) {
            Verdict::Reject(reason) => Cell {
                fitness: f64::INFINITY,
                ms: None,
                reason: Some(reason),
            },
            Verdict::Pass => {
                let ms = eval.measure(c, self.measure_iters);
                Cell {
                    fitness: ms,
                    ms: Some(ms),
                    reason: None,
                }
            }
        };
        let f = cell.fitness;
        memo.insert(c.clone(), cell);
        order.push(c.clone());
        f
    }

    fn select<'p>(
        &self,
        space: &Space,
        memo: &HashMap<Config, Cell>,
        pop: &'p [Config],
        rng: &mut Rng,
    ) -> &'p Config {
        let mut best = &pop[rng.below(pop.len())];
        for _ in 1..self.tournament {
            let c = &pop[rng.below(pop.len())];
            if Self::cmp_fit(space, memo, c, best).is_lt() {
                best = c;
            }
        }
        best
    }

    fn crossover(&self, a: &Config, b: &Config, rng: &mut Rng) -> Config {
        let vals = a
            .vals
            .iter()
            .zip(&b.vals)
            .map(|(&va, &vb)| if rng.chance(0.5) { va } else { vb })
            .collect();
        Config { vals }
    }

    fn mutate(&self, space: &Space, c: &mut Config, rng: &mut Rng) {
        for (i, p) in space.params.iter().enumerate() {
            if p.values.len() > 1 && rng.chance(self.mutation) {
                let cur = c.vals[i];
                let mut j = rng.below(p.values.len() - 1);
                if p.values[j] == cur {
                    j = p.values.len() - 1;
                }
                c.vals[i] = p.values[j];
            }
        }
    }

    fn repair(&self, space: &Space, mut c: Config, rng: &mut Rng) -> Option<Config> {
        for _ in 0..64 {
            if space.feasible(&c) {
                return Some(c);
            }
            self.mutate(space, &mut c, rng);
        }
        space.random(rng, 1024)
    }

    /// Run the hunt. Deterministic in `seed`.
    pub fn hunt<E: Evaluator>(&self, space: &Space, eval: &E, seed: u64) -> EvoReport {
        let mut rng = Rng::new(seed);
        let mut memo: HashMap<Config, Cell> = HashMap::new();
        let mut order: Vec<Config> = Vec::new();

        let mut population: Vec<Config> = Vec::new();
        let mut seen: HashSet<Config> = HashSet::new();
        for s in &self.seeds {
            if space.feasible(s) && seen.insert(s.clone()) {
                population.push(s.clone());
            }
        }
        let mut fill_tries = 0usize;
        while population.len() < self.pop && fill_tries < self.pop * 128 {
            fill_tries += 1;
            match space.random(&mut rng, 256) {
                Some(c) if seen.insert(c.clone()) => population.push(c),
                Some(_) => {}
                None => break,
            }
        }
        if population.is_empty() {
            return EvoReport {
                best: Config { vals: vec![] },
                best_name: "<none>".to_string(),
                best_ms: f64::INFINITY,
                measured: Vec::new(),
                rejected: Vec::new(),
                evaluated: 0,
                generations: 0,
            };
        }
        for c in &population.clone() {
            self.evaluate(eval, c, &mut memo, &mut order);
        }

        let mut gens_run = 0usize;
        for _ in 0..self.generations {
            gens_run += 1;
            let mut ranked = population.clone();
            ranked.sort_by(|a, b| Self::cmp_fit(space, &memo, a, b));

            let mut next: Vec<Config> = Vec::new();
            let mut nseen: HashSet<Config> = HashSet::new();
            for e in ranked.iter().take(self.elitism) {
                if nseen.insert(e.clone()) {
                    next.push(e.clone());
                }
            }
            let mut tries = 0usize;
            while next.len() < self.pop && tries < self.pop * 128 {
                tries += 1;
                let a = self.select(space, &memo, &population, &mut rng).clone();
                let b = self.select(space, &memo, &population, &mut rng).clone();
                let mut child = self.crossover(&a, &b, &mut rng);
                self.mutate(space, &mut child, &mut rng);
                let child = match self.repair(space, child, &mut rng) {
                    Some(c) => c,
                    None => continue,
                };
                if nseen.insert(child.clone()) {
                    next.push(child);
                }
            }
            if next.is_empty() {
                break;
            }
            for c in &next.clone() {
                self.evaluate(eval, c, &mut memo, &mut order);
            }
            population = next;
        }

        let mut measured: Vec<(String, f64)> = order
            .iter()
            .filter_map(|c| memo[c].ms.map(|ms| (c.name(space), ms)))
            .collect();
        measured.sort_by(|x, y| x.1.total_cmp(&y.1).then_with(|| x.0.cmp(&y.0)));
        let rejected: Vec<(String, String)> = order
            .iter()
            .filter_map(|c| memo[c].reason.clone().map(|r| (c.name(space), r)))
            .collect();

        let best = order
            .iter()
            .filter(|c| memo[*c].ms.is_some())
            .min_by(|a, b| Self::cmp_fit(space, &memo, a, b))
            .cloned()
            .unwrap_or_else(|| order[0].clone());
        let best_ms = memo[&best].ms.unwrap_or(f64::INFINITY);
        let best_name = best.name(space);

        EvoReport {
            best,
            best_name,
            best_ms,
            measured,
            rejected,
            evaluated: order.len(),
            generations: gens_run,
        }
    }
}

/// The outcome of [`Tuner::evolve`]: the winning config name and, on a miss, its [`EvoReport`].
pub struct Evolved {
    pub winner: String,
    pub from_cache: bool,
    pub report: Option<EvoReport>,
}

impl Tuner {
    /// Evolve `space` on `eval` for `(device, op, key)` — skipping the hunt on a cache hit.
    pub fn evolve<E: Evaluator>(
        &self,
        device: &str,
        op: &str,
        key: &str,
        space: &Space,
        eval: &E,
        evo: &Evolution,
        seed: u64,
    ) -> Evolved {
        if let Some(w) = self.cached_winner(device, op, key) {
            if space.parse(&w).is_some() {
                return Evolved {
                    winner: w,
                    from_cache: true,
                    report: None,
                };
            }
        }
        let report = evo.hunt(space, eval, seed);
        self.record(device, op, key, &report.best_name);
        Evolved {
            winner: report.best_name.clone(),
            from_cache: false,
            report: Some(report),
        }
    }
}
