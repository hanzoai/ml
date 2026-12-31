//! Evolutionary research engine: populations, genetic operators, MAP-Elites, ASHA, GP-BO, and cross-task gene transfer.
//!
//! The Rust peer of `hanzo_research.evolution` (Python). Every wire record (`GenomeConfig`,
//! `FitnessMetrics`, `GenomeRecord`, `AdvancementGate`, `StrategyComparisonMetrics`) shares
//! exact field names, defaults, and RFC 8785 canonical JSON SHA-256 digests (`digest()`) with
//! the Python SDK, plus a bit-identical `SplitMix64` PRNG for reproducible mutation & crossover.

use crate::canonical::rfc8785_digest;
use crate::controller::ExposureLedger;
use crate::lease::CloudLeaseManager;
use crate::lineage::{DataPurpose, LineagePolicy};
use crate::tasks::TaskDispatchOptions;
use crate::transfer::DeadEndEntry;
use crate::wal::ResearchWal;
use crate::wire::now;
use crate::{Error, Research, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

pub const POPULATIONS: &[&str] = &[
    "sentiment",
    "evidence_reasoning",
    "multiple_choice",
    "multilingual",
    "rubric_judgment",
];

pub const SEARCH_STRATEGIES: &[&str] = &[
    "sequential_finetuning",
    "random_search",
    "bayesian_optimization",
    "regularized_evolution",
    "map_elites_asha",
    "hanzo_hybrid",
];

const ADAPTATION_MODES: &[&str] = &[
    "frozen_linear",
    "layer_pool",
    "mlp_reader",
    "hierarchical_reader",
    "top_layers",
    "lora",
    "full_ft",
];
const SUPERVISION_MODES: &[&str] = &["gold_only", "hybrid", "teacher_only"];
const LOSS_TYPES: &[&str] = &["ce", "label_smoothing", "focal"];
const CURRICULA: &[&str] = &["uniform", "hard_negative", "length_stratified"];
const POOL_MODES: &[&str] = &["last", "learned_softmax", "top4_mean", "cls_plus_mean"];

pub fn genome_family_title(family: &str) -> &'static str {
    match family {
        "G00" => "Frozen UltraBERT + linear head",
        "G01" => "Frozen UltraBERT + learned layer pooling",
        "G02" => "Frozen UltraBERT + MLP reader",
        "G03" => "Top-layer fine-tuning",
        "G04" => "LoRA rank 8",
        "G05" => "LoRA rank 16",
        "G06" => "Full fine-tuning",
        "G07" => "Teacher distillation",
        "G08" => "Multi-task sentiment",
        "G09" => "Distillation + multi-task",
        "G10" => "Hard-negative curriculum",
        "G11" => "Hierarchical long-context reader",
        _ => "Custom genome",
    }
}

/// Deterministic 64-bit PRNG matching `SplitMix64` in `evolution.py` bit for bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    pub state: u64,
}

impl Default for SplitMix64 {
    fn default() -> Self {
        Self {
            state: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn rand_index(&mut self, n: usize) -> usize {
        assert!(n > 0, "n must be positive");
        (self.next_u64() % (n as u64)) as usize
    }
}

fn round_dec(x: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (x * f).round() / f
}

/// Heritable architectural, supervision, optimization, and fidelity genes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenomeConfig {
    pub backbone: String,
    pub family: String,
    pub adaptation: String,
    pub supervision: String,
    pub multitask: bool,
    pub layer_pool_mode: String,
    pub reader_hidden: i64,
    pub lora_rank: i64,
    pub unfreeze_top_k: i64,
    pub kd_alpha: f64,
    pub kd_temperature: f64,
    pub lr: f64,
    pub weight_decay: f64,
    pub dropout: f64,
    pub loss_type: String,
    pub label_smoothing: f64,
    pub focal_gamma: f64,
    pub curriculum: String,
    pub hard_negative_boost: f64,
    pub max_len: i64,
    pub max_chunks: i64,
    pub chunk_stride: i64,
    pub epochs: i64,
    pub batch_size: i64,
    pub fidelity_rung: i64,
    pub use_cached_repr: bool,
    pub warm_start_genome_id: String,
}

impl Default for GenomeConfig {
    fn default() -> Self {
        Self {
            backbone: "kai-2.0-s3".to_string(),
            family: "G00".to_string(),
            adaptation: "frozen_linear".to_string(),
            supervision: "gold_only".to_string(),
            multitask: false,
            layer_pool_mode: "last".to_string(),
            reader_hidden: 0,
            lora_rank: 0,
            unfreeze_top_k: 0,
            kd_alpha: 0.0,
            kd_temperature: 2.0,
            lr: 1e-3,
            weight_decay: 0.01,
            dropout: 0.1,
            loss_type: "ce".to_string(),
            label_smoothing: 0.0,
            focal_gamma: 0.0,
            curriculum: "uniform".to_string(),
            hard_negative_boost: 1.0,
            max_len: 512,
            max_chunks: 1,
            chunk_stride: 384,
            epochs: 5,
            batch_size: 64,
            fidelity_rung: 0,
            use_cached_repr: true,
            warm_start_genome_id: String::new(),
        }
    }
}

impl GenomeConfig {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }

    pub fn config_fingerprint(&self) -> Result<String> {
        self.digest()
    }

    pub fn structural_fingerprint(&self) -> Result<String> {
        let mut val = serde_json::to_value(self)?;
        if let Some(obj) = val.as_object_mut() {
            obj.remove("warm_start_genome_id");
        }
        Ok(rfc8785_digest(&val)?)
    }

    pub fn requires_gpu_backbone(&self) -> bool {
        (!self.use_cached_repr)
            || matches!(self.adaptation.as_str(), "top_layers" | "lora" | "full_ft")
    }

    pub fn to_feature_vector(&self) -> Vec<f64> {
        let adapt_idx = ADAPTATION_MODES
            .iter()
            .position(|&x| x == self.adaptation)
            .unwrap_or(0) as f64;
        let sup_idx = SUPERVISION_MODES
            .iter()
            .position(|&x| x == self.supervision)
            .unwrap_or(0) as f64;
        let pool_idx = POOL_MODES
            .iter()
            .position(|&x| x == self.layer_pool_mode)
            .unwrap_or(0) as f64;
        let loss_idx = LOSS_TYPES
            .iter()
            .position(|&x| x == self.loss_type)
            .unwrap_or(0) as f64;
        let curr_idx = CURRICULA
            .iter()
            .position(|&x| x == self.curriculum)
            .unwrap_or(0) as f64;
        let log_lr = (self.lr.clamp(1e-6, 1e-1).log10() + 6.0) / 5.0;
        vec![
            adapt_idx / ((ADAPTATION_MODES.len() - 1) as f64),
            sup_idx / ((SUPERVISION_MODES.len() - 1) as f64),
            if self.multitask { 1.0 } else { 0.0 },
            pool_idx / ((POOL_MODES.len() - 1) as f64),
            (self.reader_hidden as f64 / 1024.0).clamp(0.0, 1.0),
            (self.lora_rank as f64 / 32.0).clamp(0.0, 1.0),
            self.kd_alpha.clamp(0.0, 1.0),
            ((self.kd_temperature - 0.5) / 5.5).clamp(0.0, 1.0),
            log_lr.clamp(0.0, 1.0),
            loss_idx / ((LOSS_TYPES.len() - 1) as f64),
            curr_idx / ((CURRICULA.len() - 1) as f64),
        ]
    }
}

/// Multi-objective validation fitness, calibration, and resource cost.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitnessMetrics {
    pub primary_score: f64,
    pub jev_ref: f64,
    pub margin_vs_jev: f64,
    pub baseline_score: f64,
    pub gain_vs_baseline: f64,
    pub lockbox_score: Option<f64>,
    pub nll: Option<f64>,
    pub ece: Option<f64>,
    pub evaluated_n: i64,
    pub gpu_seconds: f64,
    pub cpu_seconds: f64,
    pub wall_seconds: f64,
    pub artifact_bytes: i64,
    pub per_task_scores: BTreeMap<String, f64>,
}

impl FitnessMetrics {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }
}

/// An immutable, lineage-checked evolutionary individual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenomeRecord {
    pub genome_id: String,
    pub population: String,
    pub benchmark: String,
    pub generation: i64,
    pub parent_ids: Vec<String>,
    pub operator: String,
    pub strategy: String,
    pub hypothesis: String,
    pub config: GenomeConfig,
    pub config_fingerprint: String,
    pub fitness: FitnessMetrics,
    pub evaluated: bool,
    pub verdict: String,
    pub lineage: LineagePolicy,
    pub checkpoint_uri: String,
    pub evidence_sha256: String,
    pub notes: String,
    pub created_at: String,
}

impl Default for GenomeRecord {
    fn default() -> Self {
        Self {
            genome_id: String::new(),
            population: "sentiment".to_string(),
            benchmark: String::new(),
            generation: 0,
            parent_ids: Vec::new(),
            operator: "seed".to_string(),
            strategy: "hanzo_hybrid".to_string(),
            hypothesis: String::new(),
            config: GenomeConfig::default(),
            config_fingerprint: String::new(),
            fitness: FitnessMetrics::default(),
            evaluated: false,
            verdict: "pending".to_string(),
            lineage: LineagePolicy::root(DataPurpose::Train, true),
            checkpoint_uri: String::new(),
            evidence_sha256: String::new(),
            notes: String::new(),
            created_at: String::new(),
        }
    }
}

impl GenomeRecord {
    pub fn finalize(&mut self) -> Result<()> {
        self.lineage
            .assert_trainable(if self.genome_id.is_empty() {
                "genome"
            } else {
                &self.genome_id
            })?;
        self.config_fingerprint = self.config.config_fingerprint()?;
        if self.created_at.is_empty() {
            self.created_at = now();
        }
        if self.genome_id.is_empty() {
            let seed_hash = rfc8785_digest(&json!({
                "population": self.population,
                "benchmark": self.benchmark,
                "strategy": self.strategy,
                "generation": self.generation,
                "parent_ids": self.parent_ids,
                "operator": self.operator,
                "config_fingerprint": self.config_fingerprint,
            }))?;
            self.genome_id = format!(
                "gen{:02}-{}-{}",
                self.generation,
                self.config.family.to_lowercase(),
                &seed_hash[..12]
            );
        }
        Ok(())
    }

    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdvancementDecision {
    pub passed: bool,
    pub threshold: f64,
    pub reason: String,
}

impl AdvancementDecision {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }
}

/// Principled pre-qualification gate. Never permits a threshold at or below `jev_ref`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdvancementGate {
    pub gate_id: String,
    pub benchmark: String,
    pub jev_ref: f64,
    pub min_margin_above_jev: f64,
    pub z_sampling: f64,
    pub shift_margin: f64,
    pub require_lockbox: bool,
    pub require_unexposed_sealed: bool,
}

impl Default for AdvancementGate {
    fn default() -> Self {
        Self {
            gate_id: String::new(),
            benchmark: String::new(),
            jev_ref: 0.0,
            min_margin_above_jev: 0.001,
            z_sampling: 1.0,
            shift_margin: 0.0,
            require_lockbox: false,
            require_unexposed_sealed: true,
        }
    }
}

impl AdvancementGate {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }

    pub fn threshold(&self, evaluated_n: i64) -> f64 {
        let floor = self.min_margin_above_jev.max(1e-6);
        let se = if evaluated_n > 0 && self.jev_ref > 0.0 && self.jev_ref < 1.0 {
            (self.jev_ref * (1.0 - self.jev_ref) / (evaluated_n as f64)).sqrt()
        } else {
            0.0
        };
        let thr = self.jev_ref + floor.max(self.z_sampling * se + self.shift_margin.max(0.0));
        thr.min(0.999_999)
    }

    pub fn check(
        &self,
        fitness: &FitnessMetrics,
        sealed_eval_sha: Option<&str>,
        exposure_ledger: Option<&ExposureLedger>,
    ) -> Result<AdvancementDecision> {
        if self.jev_ref <= 0.0 {
            return Ok(AdvancementDecision {
                passed: false,
                threshold: 0.0,
                reason: "invalid_jev_ref".to_string(),
            });
        }
        let thr = self.threshold(fitness.evaluated_n);
        if thr <= self.jev_ref {
            return Ok(AdvancementDecision {
                passed: false,
                threshold: thr,
                reason: "threshold_not_strictly_above_jev".to_string(),
            });
        }
        if fitness.primary_score < thr {
            return Ok(AdvancementDecision {
                passed: false,
                threshold: thr,
                reason: format!("dev_below_gate:{:.6}<{:.6}", fitness.primary_score, thr),
            });
        }
        if self.require_lockbox {
            match fitness.lockbox_score {
                None => {
                    return Ok(AdvancementDecision {
                        passed: false,
                        threshold: thr,
                        reason: "missing_lockbox_score".to_string(),
                    })
                }
                Some(lb) if lb <= self.jev_ref => {
                    return Ok(AdvancementDecision {
                        passed: false,
                        threshold: thr,
                        reason: format!("lockbox_not_above_jev:{lb:.6}<={:.6}", self.jev_ref),
                    })
                }
                _ => {}
            }
        }
        if self.require_unexposed_sealed {
            if let (Some(ledger), Some(sha)) = (exposure_ledger, sealed_eval_sha) {
                if !sha.is_empty() && ledger.is_exposed(&self.benchmark, sha)? {
                    return Ok(AdvancementDecision {
                        passed: false,
                        threshold: thr,
                        reason: "sealed_split_previously_exposed".to_string(),
                    });
                }
            }
        }
        Ok(AdvancementDecision {
            passed: true,
            threshold: thr,
            reason: "passed_advancement_gate".to_string(),
        })
    }
}

fn niche_coords(genome: &GenomeRecord) -> (&'static str, &'static str, &'static str) {
    let cfg = &genome.config;
    let compute_tier =
        if cfg.use_cached_repr && !cfg.requires_gpu_backbone() && genome.fitness.gpu_seconds <= 0.0
        {
            "cpu_cached"
        } else if genome.fitness.gpu_seconds <= 180.0 && cfg.adaptation != "full_ft" {
            "gpu_light"
        } else {
            "gpu_full"
        };

    let sup = match cfg.supervision.as_str() {
        "hybrid" => "hybrid",
        "teacher_only" => "teacher_only",
        _ => "gold_only",
    };

    let arch = match cfg.adaptation.as_str() {
        "frozen_linear" | "layer_pool" | "mlp_reader" | "hierarchical_reader" => "frozen_reader",
        "top_layers" | "lora" => "peft_layers",
        _ => "full_backbone",
    };
    (compute_tier, sup, arch)
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MapElitesCell {
    pub niche_key: String,
    pub compute_tier: String,
    pub supervision: String,
    pub arch_group: String,
    pub genome: GenomeRecord,
    pub visits: i64,
}

#[derive(Debug, Clone, Default)]
pub struct MapElitesArchive {
    pub cells: BTreeMap<String, MapElitesCell>,
}

impl MapElitesArchive {
    pub const TOTAL_NICHES: usize = 27;

    pub fn insert(&mut self, genome: GenomeRecord) -> bool {
        if !genome.evaluated {
            return false;
        }
        let (ct, sup, arch) = niche_coords(&genome);
        let key = format!("{ct}|{sup}|{arch}");
        match self.cells.get_mut(&key) {
            None => {
                self.cells.insert(
                    key.clone(),
                    MapElitesCell {
                        niche_key: key,
                        compute_tier: ct.to_string(),
                        supervision: sup.to_string(),
                        arch_group: arch.to_string(),
                        genome,
                        visits: 1,
                    },
                );
                true
            }
            Some(cur) => {
                cur.visits += 1;
                let cur_f = &cur.genome.fitness;
                let new_f = &genome.fitness;
                let better = (new_f.primary_score > cur_f.primary_score + 1e-9)
                    || ((new_f.primary_score - cur_f.primary_score).abs() <= 1e-9
                        && new_f.gpu_seconds < cur_f.gpu_seconds);
                if better {
                    cur.genome = genome;
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn elites(&self) -> Vec<GenomeRecord> {
        self.cells.values().map(|c| c.genome.clone()).collect()
    }

    pub fn coverage(&self) -> f64 {
        self.cells.len() as f64 / (Self::TOTAL_NICHES as f64)
    }

    pub fn qd_score(&self) -> f64 {
        self.cells
            .values()
            .map(|c| c.genome.fitness.primary_score.max(0.0))
            .sum()
    }
}

#[derive(Debug, Clone)]
pub struct AshaScheduler {
    pub reduction_factor: usize,
    pub min_rung_samples: usize,
    pub max_rung: i64,
    pub rungs: BTreeMap<i64, Vec<GenomeRecord>>,
    pub promoted_ids: BTreeSet<String>,
}

impl Default for AshaScheduler {
    fn default() -> Self {
        Self::new(3, 3, 3)
    }
}

impl AshaScheduler {
    pub fn new(reduction_factor: usize, min_rung_samples: usize, max_rung: i64) -> Self {
        let mut rungs = BTreeMap::new();
        let mr = max_rung.max(1);
        for r in 0..=mr {
            rungs.insert(r, Vec::new());
        }
        Self {
            reduction_factor: reduction_factor.max(2),
            min_rung_samples: min_rung_samples.max(2),
            max_rung: mr,
            rungs,
            promoted_ids: BTreeSet::new(),
        }
    }

    pub fn record(&mut self, genome: GenomeRecord) {
        if !genome.evaluated {
            return;
        }
        let r = genome.config.fidelity_rung.clamp(0, self.max_rung);
        self.rungs.entry(r).or_default().push(genome);
    }

    pub fn promotable(&self, rung: i64) -> Option<GenomeRecord> {
        if rung < 0 || rung >= self.max_rung {
            return None;
        }
        let done = self.rungs.get(&rung)?;
        if done.len() < self.min_rung_samples {
            return None;
        }
        let mut ranked = done.clone();
        ranked.sort_by(|a, b| {
            b.fitness
                .primary_score
                .partial_cmp(&a.fitness.primary_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.fitness
                        .gpu_seconds
                        .partial_cmp(&b.fitness.gpu_seconds)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.genome_id.cmp(&a.genome_id))
        });
        let k = (ranked.len() / self.reduction_factor).max(1);
        ranked
            .into_iter()
            .take(k)
            .find(|c| !self.promoted_ids.contains(&c.genome_id))
    }

    pub fn promote(&mut self, cand: &GenomeRecord) -> Result<GenomeRecord> {
        self.promoted_ids.insert(cand.genome_id.clone());
        let next_rung = (cand.config.fidelity_rung + 1).min(self.max_rung);
        let mut cfg = cand.config.clone();
        cfg.fidelity_rung = next_rung;
        if next_rung == 1 {
            cfg.epochs = (cand.config.epochs * 2).max(12);
        } else if next_rung == 2 {
            cfg.use_cached_repr = false;
            if matches!(
                cfg.adaptation.as_str(),
                "frozen_linear" | "layer_pool" | "mlp_reader"
            ) {
                cfg.adaptation = "lora".to_string();
                cfg.lora_rank = 16;
                cfg.family = if cfg.supervision == "gold_only" {
                    "G05".to_string()
                } else {
                    "G09".to_string()
                };
                cfg.lr = cfg.lr.min(2e-4);
            }
            cfg.epochs = 2;
            cfg.warm_start_genome_id = cand.genome_id.clone();
        } else {
            cfg.use_cached_repr = false;
            cfg.adaptation = "full_ft".to_string();
            cfg.family = if cfg.multitask && cfg.supervision != "gold_only" {
                "G09".to_string()
            } else {
                "G06".to_string()
            };
            cfg.lr = cfg.lr.min(2e-5);
            cfg.epochs = 3;
            cfg.warm_start_genome_id = cand.genome_id.clone();
        }
        let mut child = GenomeRecord {
            population: cand.population.clone(),
            benchmark: cand.benchmark.clone(),
            generation: cand.generation + 1,
            parent_ids: vec![cand.genome_id.clone()],
            operator: format!(
                "asha_promote:r{}->r{}",
                cand.config.fidelity_rung, next_rung
            ),
            strategy: cand.strategy.clone(),
            hypothesis: format!(
                "ASHA promotion of top rung-{} survivor {} ({:.4})",
                cand.config.fidelity_rung, cand.genome_id, cand.fitness.primary_score
            ),
            config: cfg,
            lineage: LineagePolicy::derive(DataPurpose::Train, true, &[&cand.lineage]),
            ..GenomeRecord::default()
        };
        child.finalize()?;
        Ok(child)
    }
}

pub fn pareto_frontier(genomes: &[GenomeRecord]) -> Vec<GenomeRecord> {
    let evaled: Vec<&GenomeRecord> = genomes.iter().filter(|g| g.evaluated).collect();
    let mut frontier = Vec::new();
    for a in &evaled {
        let mut dominated = false;
        let fa = &a.fitness;
        for b in &evaled {
            if a.genome_id == b.genome_id {
                continue;
            }
            let fb = &b.fitness;
            let no_worse = fb.primary_score >= fa.primary_score - 1e-12
                && fb.gpu_seconds <= fa.gpu_seconds + 1e-9
                && fb.artifact_bytes <= fa.artifact_bytes;
            let strictly_better = fb.primary_score > fa.primary_score + 1e-9
                || fb.gpu_seconds < fa.gpu_seconds - 1e-6
                || fb.artifact_bytes < fa.artifact_bytes;
            if no_worse && strictly_better {
                dominated = true;
                break;
            }
        }
        if !dominated {
            frontier.push((*a).clone());
        }
    }
    frontier.sort_by(|a, b| {
        b.fitness
            .primary_score
            .partial_cmp(&a.fitness.primary_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.fitness
                    .gpu_seconds
                    .partial_cmp(&b.fitness.gpu_seconds)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.genome_id.cmp(&b.genome_id))
    });
    frontier
}

pub fn seed_genome_templates(backbone: &str) -> Vec<GenomeConfig> {
    let b = backbone.to_string();
    vec![
        GenomeConfig {
            backbone: b.clone(),
            family: "G00".into(),
            adaptation: "frozen_linear".into(),
            lr: 3e-3,
            epochs: 15,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G01".into(),
            adaptation: "layer_pool".into(),
            layer_pool_mode: "learned_softmax".into(),
            lr: 3e-3,
            epochs: 18,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G02".into(),
            adaptation: "mlp_reader".into(),
            layer_pool_mode: "learned_softmax".into(),
            reader_hidden: 512,
            dropout: 0.15,
            lr: 2e-3,
            epochs: 20,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G03".into(),
            adaptation: "top_layers".into(),
            unfreeze_top_k: 4,
            lr: 5e-5,
            epochs: 2,
            batch_size: 16,
            use_cached_repr: false,
            fidelity_rung: 2,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G04".into(),
            adaptation: "lora".into(),
            lora_rank: 8,
            lr: 2e-4,
            epochs: 2,
            batch_size: 16,
            use_cached_repr: false,
            fidelity_rung: 2,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G05".into(),
            adaptation: "lora".into(),
            lora_rank: 16,
            lr: 1.5e-4,
            epochs: 2,
            batch_size: 16,
            use_cached_repr: false,
            fidelity_rung: 2,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G06".into(),
            adaptation: "full_ft".into(),
            lr: 2e-5,
            epochs: 2,
            batch_size: 16,
            use_cached_repr: false,
            fidelity_rung: 3,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G07".into(),
            adaptation: "mlp_reader".into(),
            layer_pool_mode: "learned_softmax".into(),
            reader_hidden: 512,
            supervision: "hybrid".into(),
            kd_alpha: 0.6,
            kd_temperature: 2.0,
            lr: 2e-3,
            epochs: 22,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G08".into(),
            adaptation: "mlp_reader".into(),
            layer_pool_mode: "learned_softmax".into(),
            reader_hidden: 512,
            multitask: true,
            lr: 2e-3,
            epochs: 20,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G09".into(),
            adaptation: "mlp_reader".into(),
            layer_pool_mode: "learned_softmax".into(),
            reader_hidden: 512,
            multitask: true,
            supervision: "hybrid".into(),
            kd_alpha: 0.65,
            kd_temperature: 2.0,
            lr: 2e-3,
            epochs: 24,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b.clone(),
            family: "G10".into(),
            adaptation: "mlp_reader".into(),
            layer_pool_mode: "learned_softmax".into(),
            reader_hidden: 512,
            multitask: true,
            supervision: "hybrid".into(),
            kd_alpha: 0.5,
            curriculum: "hard_negative".into(),
            hard_negative_boost: 2.5,
            loss_type: "focal".into(),
            focal_gamma: 1.5,
            lr: 1.5e-3,
            epochs: 24,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
        GenomeConfig {
            backbone: b,
            family: "G11".into(),
            adaptation: "hierarchical_reader".into(),
            layer_pool_mode: "learned_softmax".into(),
            reader_hidden: 512,
            max_len: 2048,
            max_chunks: 6,
            chunk_stride: 384,
            supervision: "hybrid".into(),
            kd_alpha: 0.5,
            lr: 1.5e-3,
            epochs: 22,
            fidelity_rung: 1,
            ..GenomeConfig::default()
        },
    ]
}

fn infer_family_tag(cfg: &GenomeConfig) -> String {
    if cfg.adaptation == "hierarchical_reader" || cfg.max_chunks > 1 {
        return "G11".into();
    }
    if cfg.curriculum == "hard_negative" {
        return "G10".into();
    }
    if cfg.multitask && matches!(cfg.supervision.as_str(), "hybrid" | "teacher_only") {
        return "G09".into();
    }
    if cfg.multitask {
        return "G08".into();
    }
    if matches!(cfg.supervision.as_str(), "hybrid" | "teacher_only")
        && matches!(
            cfg.adaptation.as_str(),
            "frozen_linear" | "layer_pool" | "mlp_reader"
        )
    {
        return "G07".into();
    }
    if cfg.adaptation == "full_ft" {
        return "G06".into();
    }
    if cfg.adaptation == "lora" {
        return if cfg.lora_rank >= 12 {
            "G05".into()
        } else {
            "G04".into()
        };
    }
    if cfg.adaptation == "top_layers" {
        return "G03".into();
    }
    if cfg.adaptation == "mlp_reader" {
        return "G02".into();
    }
    if cfg.adaptation == "layer_pool" {
        return "G01".into();
    }
    "G00".into()
}

pub fn mutate_config(
    parent: &GenomeConfig,
    rng: &mut SplitMix64,
    allow_gpu_escalation: bool,
) -> (GenomeConfig, String) {
    let mut cfg = parent.clone();
    let mut loci = vec![
        "lr",
        "supervision",
        "kd_params",
        "layer_pool_mode",
        "reader_hidden",
        "loss_type",
        "curriculum",
        "multitask",
        "dropout_wd",
        "hierarchical",
    ];
    if allow_gpu_escalation {
        loci.push("adaptation");
    }
    let locus = loci[rng.rand_index(loci.len())].to_string();

    match locus.as_str() {
        "lr" => {
            let factors = [0.5, 0.7, 1.4, 2.0];
            let f = factors[rng.rand_index(factors.len())];
            cfg.lr = round_dec((cfg.lr * f).clamp(5e-6, 2e-2), 8);
        }
        "supervision" => {
            cfg.supervision =
                SUPERVISION_MODES[rng.rand_index(SUPERVISION_MODES.len())].to_string();
            cfg.kd_alpha = match cfg.supervision.as_str() {
                "gold_only" => 0.0,
                "teacher_only" => 1.0,
                _ => {
                    let alphas = [0.35, 0.5, 0.65, 0.8];
                    alphas[rng.rand_index(alphas.len())]
                }
            };
        }
        "kd_params" => {
            cfg.supervision = "hybrid".to_string();
            let alphas = [0.25, 0.4, 0.55, 0.7, 0.85];
            let temps = [1.0, 1.5, 2.0, 3.0, 4.0];
            cfg.kd_alpha = alphas[rng.rand_index(alphas.len())];
            cfg.kd_temperature = temps[rng.rand_index(temps.len())];
        }
        "layer_pool_mode" => {
            cfg.layer_pool_mode = POOL_MODES[rng.rand_index(POOL_MODES.len())].to_string();
            if cfg.adaptation == "frozen_linear" && cfg.layer_pool_mode != "last" {
                cfg.adaptation = "layer_pool".to_string();
            }
        }
        "reader_hidden" => {
            let hiddens = [0i64, 256, 512, 768, 1024];
            let h = hiddens[rng.rand_index(hiddens.len())];
            cfg.reader_hidden = h;
            if h > 0 && matches!(cfg.adaptation.as_str(), "frozen_linear" | "layer_pool") {
                cfg.adaptation = "mlp_reader".to_string();
            } else if h == 0 && cfg.adaptation == "mlp_reader" {
                cfg.adaptation = if cfg.layer_pool_mode != "last" {
                    "layer_pool".to_string()
                } else {
                    "frozen_linear".to_string()
                };
            }
        }
        "loss_type" => {
            let lt = LOSS_TYPES[rng.rand_index(LOSS_TYPES.len())];
            cfg.loss_type = lt.to_string();
            cfg.label_smoothing = if lt == "label_smoothing" { 0.05 } else { 0.0 };
            cfg.focal_gamma = if lt == "focal" { 1.5 } else { 0.0 };
        }
        "curriculum" => {
            let cur = CURRICULA[rng.rand_index(CURRICULA.len())];
            cfg.curriculum = cur.to_string();
            cfg.hard_negative_boost = if cur == "hard_negative" { 2.5 } else { 1.0 };
        }
        "multitask" => {
            cfg.multitask = !cfg.multitask;
        }
        "dropout_wd" => {
            let drops = [0.05, 0.1, 0.2, 0.3];
            let wds = [0.001, 0.01, 0.05, 0.1];
            cfg.dropout = drops[rng.rand_index(drops.len())];
            cfg.weight_decay = wds[rng.rand_index(wds.len())];
        }
        "hierarchical" => {
            if cfg.max_chunks <= 1 {
                cfg.adaptation = "hierarchical_reader".to_string();
                cfg.max_chunks = 6;
                cfg.max_len = 2048;
                if cfg.reader_hidden == 0 {
                    cfg.reader_hidden = 512;
                }
            } else {
                cfg.adaptation = if cfg.reader_hidden > 0 {
                    "mlp_reader".to_string()
                } else {
                    "layer_pool".to_string()
                };
                cfg.max_chunks = 1;
                cfg.max_len = 512;
            }
        }
        "adaptation" => {
            let gpu_modes = ["top_layers", "lora", "lora", "full_ft"];
            let m = gpu_modes[rng.rand_index(gpu_modes.len())];
            cfg.adaptation = m.to_string();
            cfg.use_cached_repr = false;
            match m {
                "top_layers" => {
                    cfg.unfreeze_top_k = 4;
                    cfg.lr = 5e-5;
                    cfg.fidelity_rung = 2;
                    cfg.epochs = 2;
                    cfg.batch_size = 16;
                }
                "lora" => {
                    let ranks = [8i64, 16];
                    cfg.lora_rank = ranks[rng.rand_index(2)];
                    cfg.lr = 1.5e-4;
                    cfg.fidelity_rung = 2;
                    cfg.epochs = 2;
                    cfg.batch_size = 16;
                }
                _ => {
                    cfg.lr = 2e-5;
                    cfg.fidelity_rung = 3;
                    cfg.epochs = 2;
                    cfg.batch_size = 16;
                }
            }
        }
        _ => {}
    }

    cfg.family = infer_family_tag(&cfg);
    (cfg, locus)
}

pub fn crossover_configs(
    parent_a: &GenomeConfig,
    parent_b: &GenomeConfig,
    rng: &mut SplitMix64,
) -> Result<GenomeConfig> {
    if parent_a.backbone != parent_b.backbone {
        return Err(Error::Message(format!(
            "Incompatible backbones for crossover: {} vs {}",
            parent_a.backbone, parent_b.backbone
        )));
    }
    let mut cfg = GenomeConfig {
        backbone: parent_a.backbone.clone(),
        ..GenomeConfig::default()
    };
    let pick_a = |r: &mut SplitMix64| (r.next_u64() & 1) == 0;

    if pick_a(rng) {
        cfg.adaptation = parent_a.adaptation.clone();
        cfg.reader_hidden = parent_a.reader_hidden;
        cfg.lora_rank = parent_a.lora_rank;
        cfg.unfreeze_top_k = parent_a.unfreeze_top_k;
        cfg.use_cached_repr = parent_a.use_cached_repr;
        cfg.fidelity_rung = parent_a.fidelity_rung;
        cfg.epochs = parent_a.epochs;
        cfg.batch_size = parent_a.batch_size;
        cfg.max_len = parent_a.max_len;
        cfg.max_chunks = parent_a.max_chunks;
        cfg.chunk_stride = parent_a.chunk_stride;
    } else {
        cfg.adaptation = parent_b.adaptation.clone();
        cfg.reader_hidden = parent_b.reader_hidden;
        cfg.lora_rank = parent_b.lora_rank;
        cfg.unfreeze_top_k = parent_b.unfreeze_top_k;
        cfg.use_cached_repr = parent_b.use_cached_repr;
        cfg.fidelity_rung = parent_b.fidelity_rung;
        cfg.epochs = parent_b.epochs;
        cfg.batch_size = parent_b.batch_size;
        cfg.max_len = parent_b.max_len;
        cfg.max_chunks = parent_b.max_chunks;
        cfg.chunk_stride = parent_b.chunk_stride;
    }

    if pick_a(rng) {
        cfg.supervision = parent_a.supervision.clone();
        cfg.kd_alpha = parent_a.kd_alpha;
        cfg.kd_temperature = parent_a.kd_temperature;
    } else {
        cfg.supervision = parent_b.supervision.clone();
        cfg.kd_alpha = parent_b.kd_alpha;
        cfg.kd_temperature = parent_b.kd_temperature;
    }

    cfg.layer_pool_mode = if pick_a(rng) {
        parent_a.layer_pool_mode.clone()
    } else {
        parent_b.layer_pool_mode.clone()
    };
    cfg.multitask = if pick_a(rng) {
        parent_a.multitask
    } else {
        parent_b.multitask
    };

    if pick_a(rng) {
        cfg.lr = parent_a.lr;
        cfg.weight_decay = parent_a.weight_decay;
        cfg.dropout = parent_a.dropout;
    } else {
        cfg.lr = parent_b.lr;
        cfg.weight_decay = parent_b.weight_decay;
        cfg.dropout = parent_b.dropout;
    }

    if pick_a(rng) {
        cfg.loss_type = parent_a.loss_type.clone();
        cfg.label_smoothing = parent_a.label_smoothing;
        cfg.focal_gamma = parent_a.focal_gamma;
    } else {
        cfg.loss_type = parent_b.loss_type.clone();
        cfg.label_smoothing = parent_b.label_smoothing;
        cfg.focal_gamma = parent_b.focal_gamma;
    }

    if pick_a(rng) {
        cfg.curriculum = parent_a.curriculum.clone();
        cfg.hard_negative_boost = parent_a.hard_negative_boost;
    } else {
        cfg.curriculum = parent_b.curriculum.clone();
        cfg.hard_negative_boost = parent_b.hard_negative_boost;
    }

    cfg.warm_start_genome_id.clear();
    if cfg.requires_gpu_backbone() && cfg.lr > 5e-4 {
        cfg.lr = if cfg.adaptation == "lora" {
            1.5e-4
        } else {
            3e-5
        };
    } else if !cfg.requires_gpu_backbone() && cfg.lr < 2e-4 {
        cfg.lr = 1.5e-3;
    }
    cfg.family = infer_family_tag(&cfg);
    Ok(cfg)
}

pub fn spawn_mutated_genome(
    parent: &GenomeRecord,
    rng: &mut SplitMix64,
    strategy: &str,
    allow_gpu_escalation: bool,
) -> Result<GenomeRecord> {
    let (mut cfg, locus) = mutate_config(&parent.config, rng, allow_gpu_escalation);
    if cfg.requires_gpu_backbone() && !parent.checkpoint_uri.is_empty() {
        cfg.warm_start_genome_id = parent.genome_id.clone();
    }
    let mut child = GenomeRecord {
        population: parent.population.clone(),
        benchmark: parent.benchmark.clone(),
        generation: parent.generation + 1,
        parent_ids: vec![parent.genome_id.clone()],
        operator: format!("mutate:{locus}"),
        strategy: strategy.to_string(),
        hypothesis: format!(
            "Mutate `{locus}` from parent {} ({:.4}) -> {}",
            parent.genome_id, parent.fitness.primary_score, cfg.family
        ),
        config: cfg,
        lineage: LineagePolicy::derive(DataPurpose::Train, true, &[&parent.lineage]),
        ..GenomeRecord::default()
    };
    child.finalize()?;
    Ok(child)
}

pub fn spawn_crossover_genome(
    parent_a: &GenomeRecord,
    parent_b: &GenomeRecord,
    rng: &mut SplitMix64,
    strategy: &str,
) -> Result<GenomeRecord> {
    let mut cfg = crossover_configs(&parent_a.config, &parent_b.config, rng)?;
    let better = if parent_a.fitness.primary_score >= parent_b.fitness.primary_score {
        parent_a
    } else {
        parent_b
    };
    if cfg.requires_gpu_backbone() && !better.checkpoint_uri.is_empty() {
        cfg.warm_start_genome_id = better.genome_id.clone();
    }
    let mut child = GenomeRecord {
        population: better.population.clone(),
        benchmark: better.benchmark.clone(),
        generation: parent_a.generation.max(parent_b.generation) + 1,
        parent_ids: vec![parent_a.genome_id.clone(), parent_b.genome_id.clone()],
        operator: "crossover:homologous".to_string(),
        strategy: strategy.to_string(),
        hypothesis: format!(
            "Crossover {} ({}) x {} ({}) -> {}",
            parent_a.genome_id,
            parent_a.config.family,
            parent_b.genome_id,
            parent_b.config.family,
            cfg.family
        ),
        config: cfg,
        lineage: LineagePolicy::derive(
            DataPurpose::Train,
            true,
            &[&parent_a.lineage, &parent_b.lineage],
        ),
        ..GenomeRecord::default()
    };
    child.finalize()?;
    Ok(child)
}

pub fn transfer_genes(
    donor: &GenomeRecord,
    target_population: &str,
    target_benchmark: &str,
    recipient_base: Option<&GenomeConfig>,
    strategy: &str,
) -> Result<GenomeRecord> {
    if matches!(donor.verdict.as_str(), "refuted" | "dead_end" | "failed") {
        return Err(Error::Message(format!(
            "Refusing to transfer genes from refuted/failed genome {}",
            donor.genome_id
        )));
    }
    let mut cfg = recipient_base.cloned().unwrap_or_else(|| GenomeConfig {
        backbone: donor.config.backbone.clone(),
        ..GenomeConfig::default()
    });
    let dc = &donor.config;
    cfg.layer_pool_mode = dc.layer_pool_mode.clone();
    cfg.reader_hidden = dc.reader_hidden;
    cfg.supervision = dc.supervision.clone();
    cfg.kd_alpha = dc.kd_alpha;
    cfg.kd_temperature = dc.kd_temperature;
    cfg.loss_type = dc.loss_type.clone();
    cfg.label_smoothing = dc.label_smoothing;
    cfg.focal_gamma = dc.focal_gamma;
    cfg.curriculum = dc.curriculum.clone();
    cfg.hard_negative_boost = dc.hard_negative_boost;
    cfg.dropout = dc.dropout;
    cfg.weight_decay = dc.weight_decay;

    if cfg.reader_hidden > 0 && matches!(cfg.adaptation.as_str(), "frozen_linear" | "layer_pool") {
        cfg.adaptation = "mlp_reader".to_string();
    } else if cfg.layer_pool_mode != "last" && cfg.adaptation == "frozen_linear" {
        cfg.adaptation = "layer_pool".to_string();
    }
    cfg.family = infer_family_tag(&cfg);

    let mut child = GenomeRecord {
        population: target_population.to_string(),
        benchmark: target_benchmark.to_string(),
        generation: donor.generation + 1,
        parent_ids: vec![donor.genome_id.clone()],
        operator: format!("gene_transfer:{}->{target_benchmark}", donor.benchmark),
        strategy: strategy.to_string(),
        hypothesis: format!(
            "Cross-task transfer of {} genes (pool={}, sup={}, loss={}, curr={}) from {} ({:.4}) to {target_benchmark}",
            donor.config.family,
            cfg.layer_pool_mode,
            cfg.supervision,
            cfg.loss_type,
            cfg.curriculum,
            donor.benchmark,
            donor.fitness.primary_score
        ),
        config: cfg,
        lineage: LineagePolicy::derive(DataPurpose::Train, true, &[&donor.lineage]),
        ..GenomeRecord::default()
    };
    child.finalize()?;
    Ok(child)
}

// ── Exact Matérn-5/2 Gaussian Process + Expected Improvement ──

fn matern52(a: &[f64], b: &[f64], length_scale: f64) -> f64 {
    let mut sq = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x - y) / length_scale;
        sq += d * d;
    }
    let r = sq.sqrt();
    let s5 = 5.0f64.sqrt() * r;
    (1.0 + s5 + (5.0 / 3.0) * sq) * (-s5).exp()
}

fn cholesky(mat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = mat.len();
    let mut low = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..j {
                s += low[i][k] * low[j][k];
            }
            if i == j {
                low[i][j] = (mat[i][i] - s).max(1e-12).sqrt();
            } else {
                low[i][j] = (mat[i][j] - s) / low[j][j];
            }
        }
    }
    low
}

fn solve_lower(low: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let n = low.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for k in 0..i {
            s += low[i][k] * y[k];
        }
        y[i] = (rhs[i] - s) / low[i][i];
    }
    y
}

fn solve_upper_t(low: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let n = low.len();
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = 0.0;
        for k in (i + 1)..n {
            s += low[k][i] * x[k];
        }
        x[i] = (rhs[i] - s) / low[i][i];
    }
    x
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (< 1.5e-7 max error)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn norm_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf_approx(z / std::f64::consts::SQRT_2))
}

pub fn gp_matern52_ei(
    observed_x: &[Vec<f64>],
    observed_y: &[f64],
    candidates_x: &[Vec<f64>],
    noise_var: f64,
    xi: f64,
) -> Vec<f64> {
    let n = observed_x.len();
    if n == 0 || candidates_x.is_empty() {
        return vec![1.0; candidates_x.len()];
    }
    let mean_y: f64 = observed_y.iter().sum::<f64>() / (n as f64);
    let var_y: f64 = observed_y.iter().map(|y| (y - mean_y).powi(2)).sum::<f64>() / (n as f64);
    let std_y = if var_y > 1e-12 { var_y.sqrt() } else { 1.0 };
    let norm_y: Vec<f64> = observed_y.iter().map(|y| (y - mean_y) / std_y).collect();
    let best_y = norm_y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let mut k_mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            k_mat[i][j] = matern52(&observed_x[i], &observed_x[j], 0.65)
                + if i == j { noise_var } else { 0.0 };
        }
    }
    let low = cholesky(&k_mat);
    let alpha = solve_upper_t(&low, &solve_lower(&low, &norm_y));

    let mut eis = Vec::with_capacity(candidates_x.len());
    for cx in candidates_x {
        let k_star: Vec<f64> = observed_x.iter().map(|ox| matern52(cx, ox, 0.65)).collect();
        let mu: f64 = k_star.iter().zip(alpha.iter()).map(|(a, b)| a * b).sum();
        let v = solve_lower(&low, &k_star);
        let sigma2 = (1.0 - v.iter().map(|vi| vi * vi).sum::<f64>()).max(1e-12);
        let sigma = sigma2.sqrt();
        let imp = mu - best_y - (xi / std_y);
        let z = imp / sigma;
        let ei = imp * norm_cdf(z) + sigma * norm_pdf(z);
        eis.push((ei * std_y).max(0.0));
    }
    eis
}

// ── Resource Admission & Search Engine ──

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceStatus {
    pub admitted: bool,
    pub available_ram_gib: f64,
    pub available_vram_gib: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceAdmissionPolicy {
    pub min_available_ram_gib: f64,
    pub min_available_vram_gib: f64,
}

impl Default for ResourceAdmissionPolicy {
    fn default() -> Self {
        Self {
            min_available_ram_gib: 12.0,
            min_available_vram_gib: 4.0,
        }
    }
}

impl ResourceAdmissionPolicy {
    pub fn check_host(&self, require_gpu: bool, free_vram_bytes: Option<u64>) -> ResourceStatus {
        let mut avail_kb = 0u64;
        if let Ok(text) = fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        avail_kb = tok.parse::<u64>().unwrap_or(0);
                    }
                    break;
                }
            }
        }
        let ram_gib = if avail_kb > 0 {
            avail_kb as f64 / (1024.0 * 1024.0)
        } else {
            64.0
        };
        if ram_gib < self.min_available_ram_gib {
            return ResourceStatus {
                admitted: false,
                available_ram_gib: round_dec(ram_gib, 3),
                available_vram_gib: 0.0,
                reason: format!(
                    "insufficient_ram:{ram_gib:.2}GiB<{:.2}GiB",
                    self.min_available_ram_gib
                ),
            };
        }
        if !require_gpu {
            return ResourceStatus {
                admitted: true,
                available_ram_gib: round_dec(ram_gib, 3),
                available_vram_gib: 0.0,
                reason: "admitted_cpu".to_string(),
            };
        }
        let vram_gib = free_vram_bytes
            .map(|b| b as f64 / ((1u64 << 30) as f64))
            .unwrap_or(ram_gib);
        if vram_gib < self.min_available_vram_gib {
            return ResourceStatus {
                admitted: false,
                available_ram_gib: round_dec(ram_gib, 3),
                available_vram_gib: round_dec(vram_gib, 3),
                reason: format!(
                    "insufficient_vram:{vram_gib:.2}GiB<{:.2}GiB",
                    self.min_available_vram_gib
                ),
            };
        }
        ResourceStatus {
            admitted: true,
            available_ram_gib: round_dec(ram_gib, 3),
            available_vram_gib: round_dec(vram_gib, 3),
            reason: "admitted_gpu".to_string(),
        }
    }
}

pub struct SearchStrategyEngine {
    pub strategy: String,
    pub population: String,
    pub benchmark: String,
    pub backbone: String,
    pub rng: SplitMix64,
    pub reg_evo_window: usize,
    pub reg_evo_tournament: usize,
    pub history: Vec<GenomeRecord>,
    pub aging_queue: VecDeque<GenomeRecord>,
    pub archive: MapElitesArchive,
    pub asha: AshaScheduler,
    pub seen_fingerprints: BTreeSet<String>,
    pub dead_end_fingerprints: BTreeSet<String>,
    pub donor_pool: Vec<GenomeRecord>,
    seq_cursor: usize,
}

impl SearchStrategyEngine {
    pub fn new(
        strategy: &str,
        population: &str,
        benchmark: &str,
        backbone: &str,
        seed: u64,
    ) -> Result<Self> {
        if !SEARCH_STRATEGIES.contains(&strategy) {
            return Err(Error::Message(format!("Unknown strategy {strategy:?}")));
        }
        if !POPULATIONS.contains(&population) {
            return Err(Error::Message(format!("Unknown population {population:?}")));
        }
        Ok(Self {
            strategy: strategy.to_string(),
            population: population.to_string(),
            benchmark: benchmark.to_string(),
            backbone: backbone.to_string(),
            rng: SplitMix64::new(seed),
            reg_evo_window: 24,
            reg_evo_tournament: 6,
            history: Vec::new(),
            aging_queue: VecDeque::with_capacity(24),
            archive: MapElitesArchive::default(),
            asha: AshaScheduler::default(),
            seen_fingerprints: BTreeSet::new(),
            dead_end_fingerprints: BTreeSet::new(),
            donor_pool: Vec::new(),
            seq_cursor: 0,
        })
    }

    pub fn register_dead_end(&mut self, fingerprint: &str) {
        if !fingerprint.is_empty() {
            self.dead_end_fingerprints.insert(fingerprint.to_string());
        }
    }

    pub fn register_donor(&mut self, donor: GenomeRecord) {
        if donor.evaluated && !matches!(donor.verdict.as_str(), "refuted" | "dead_end" | "failed") {
            self.donor_pool.push(donor);
        }
    }

    pub fn observe(&mut self, mut genome: GenomeRecord) -> Result<()> {
        genome.finalize()?;
        let sfp = genome.config.structural_fingerprint()?;
        self.seen_fingerprints.insert(sfp.clone());
        self.seen_fingerprints
            .insert(genome.config_fingerprint.clone());
        if matches!(genome.verdict.as_str(), "refuted" | "dead_end" | "failed") {
            self.dead_end_fingerprints.insert(sfp);
        }
        if genome.evaluated {
            if self.aging_queue.len() >= self.reg_evo_window {
                self.aging_queue.pop_front();
            }
            self.aging_queue.push_back(genome.clone());
            self.archive.insert(genome.clone());
            self.asha.record(genome.clone());
        }
        self.history.push(genome);
        Ok(())
    }

    fn is_novel(&self, cfg: &GenomeConfig) -> Result<bool> {
        let sfp = cfg.structural_fingerprint()?;
        Ok(!self.seen_fingerprints.contains(&sfp) && !self.dead_end_fingerprints.contains(&sfp))
    }

    fn wrap_seed(&self, cfg: GenomeConfig, op: &str) -> Result<GenomeRecord> {
        let hyp = format!("Seed {}: {}", cfg.family, genome_family_title(&cfg.family));
        let mut g = GenomeRecord {
            population: self.population.clone(),
            benchmark: self.benchmark.clone(),
            generation: 0,
            operator: op.to_string(),
            strategy: self.strategy.clone(),
            hypothesis: hyp,
            config: cfg,
            ..GenomeRecord::default()
        };
        g.finalize()?;
        Ok(g)
    }

    fn random_config(&mut self, cached_only: bool, allow_gpu: bool) -> GenomeConfig {
        let mut seeds = seed_genome_templates(&self.backbone);
        if cached_only {
            seeds.retain(|s| s.use_cached_repr && !s.requires_gpu_backbone());
        }
        let base = &seeds[self.rng.rand_index(seeds.len())];
        let (mut cfg, _) = mutate_config(base, &mut self.rng, allow_gpu && !cached_only);
        if cached_only && cfg.requires_gpu_backbone() {
            cfg.use_cached_repr = true;
            cfg.adaptation = if cfg.reader_hidden > 0 {
                "mlp_reader".to_string()
            } else {
                "layer_pool".to_string()
            };
            cfg.family = infer_family_tag(&cfg);
        }
        cfg
    }

    pub fn propose_one(&mut self, allow_gpu: bool) -> Result<GenomeRecord> {
        let mut seeds = seed_genome_templates(&self.backbone);
        if !allow_gpu {
            seeds.retain(|s| !s.requires_gpu_backbone());
        }

        if self.strategy == "sequential_finetuning" {
            while self.seq_cursor < seeds.len() {
                let cand = seeds[self.seq_cursor].clone();
                self.seq_cursor += 1;
                if self.is_novel(&cand)? {
                    self.seen_fingerprints
                        .insert(cand.structural_fingerprint()?);
                    return self.wrap_seed(cand, &format!("sequential_step:{}", self.seq_cursor));
                }
            }
        }

        if self.strategy == "random_search" {
            for _ in 0..128 {
                let cand = self.random_config(!allow_gpu, allow_gpu);
                if self.is_novel(&cand)? {
                    self.seen_fingerprints
                        .insert(cand.structural_fingerprint()?);
                    return self.wrap_seed(cand, "random_sample");
                }
            }
        }

        let evaled: Vec<GenomeRecord> = self
            .history
            .iter()
            .filter(|g| g.evaluated)
            .cloned()
            .collect();
        if evaled.len() < 4 {
            for s in seeds {
                if self.is_novel(&s)? {
                    self.seen_fingerprints.insert(s.structural_fingerprint()?);
                    return self.wrap_seed(s, "population_seed");
                }
            }
        }

        if self.strategy == "bayesian_optimization" {
            let obs_x: Vec<Vec<f64>> = evaled
                .iter()
                .map(|g| g.config.to_feature_vector())
                .collect();
            let obs_y: Vec<f64> = evaled.iter().map(|g| g.fitness.primary_score).collect();
            let mut pool = Vec::new();
            for _ in 0..64 {
                let c = self.random_config(!allow_gpu, allow_gpu);
                if self.is_novel(&c)? {
                    pool.push(c);
                }
            }
            if !pool.is_empty() {
                let cand_x: Vec<Vec<f64>> = pool.iter().map(|c| c.to_feature_vector()).collect();
                let eis = gp_matern52_ei(&obs_x, &obs_y, &cand_x, 1e-4, 0.002);
                let best_idx = (0..pool.len())
                    .max_by(|&a, &b| {
                        eis[a]
                            .partial_cmp(&eis[b])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(0);
                let chosen = pool.swap_remove(best_idx);
                self.seen_fingerprints
                    .insert(chosen.structural_fingerprint()?);
                let best_parent = evaled
                    .iter()
                    .max_by(|a, b| {
                        a.fitness
                            .primary_score
                            .partial_cmp(&b.fitness.primary_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap();
                let mut rec = GenomeRecord {
                    population: self.population.clone(),
                    benchmark: self.benchmark.clone(),
                    generation: best_parent.generation + 1,
                    parent_ids: vec![best_parent.genome_id.clone()],
                    operator: format!("gp_ei:ei={:.5}", eis[best_idx]),
                    strategy: self.strategy.clone(),
                    hypothesis: format!(
                        "GP-Matérn52 Expected Improvement max candidate ({}, EI={:.5})",
                        chosen.family, eis[best_idx]
                    ),
                    config: chosen,
                    lineage: LineagePolicy::derive(
                        DataPurpose::Train,
                        true,
                        &[&best_parent.lineage],
                    ),
                    ..GenomeRecord::default()
                };
                rec.finalize()?;
                return Ok(rec);
            }
        }

        if self.strategy == "regularized_evolution" {
            let window: Vec<GenomeRecord> = if self.aging_queue.is_empty() {
                evaled.clone()
            } else {
                self.aging_queue.iter().cloned().collect()
            };
            for _ in 0..64 {
                let k = window.len().min(self.reg_evo_tournament);
                let mut sample: Vec<&GenomeRecord> = (0..k)
                    .map(|_| &window[self.rng.rand_index(window.len())])
                    .collect();
                sample.sort_by(|a, b| {
                    b.fitness
                        .primary_score
                        .partial_cmp(&a.fitness.primary_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let child = if sample.len() >= 2
                    && self.rng.next_f64() < 0.30
                    && sample[0].config.backbone == sample[1].config.backbone
                {
                    spawn_crossover_genome(sample[0], sample[1], &mut self.rng, &self.strategy)?
                } else {
                    spawn_mutated_genome(sample[0], &mut self.rng, &self.strategy, allow_gpu)?
                };
                if !allow_gpu && child.config.requires_gpu_backbone() {
                    continue;
                }
                if self.is_novel(&child.config)? {
                    self.seen_fingerprints
                        .insert(child.config.structural_fingerprint()?);
                    return Ok(child);
                }
            }
        }

        if self.strategy == "map_elites_asha" || self.strategy == "hanzo_hybrid" {
            if self.strategy == "hanzo_hybrid" {
                let donors = self.donor_pool.clone();
                for donor in &donors {
                    if donor.benchmark != self.benchmark {
                        let best_local = evaled
                            .iter()
                            .max_by(|a, b| {
                                a.fitness
                                    .primary_score
                                    .partial_cmp(&b.fitness.primary_score)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .unwrap();
                        let mut transferred = transfer_genes(
                            donor,
                            &self.population,
                            &self.benchmark,
                            Some(&best_local.config),
                            &self.strategy,
                        )?;
                        if !allow_gpu && transferred.config.requires_gpu_backbone() {
                            transferred.config.use_cached_repr = true;
                            transferred.config.adaptation = "mlp_reader".into();
                            transferred.config.fidelity_rung = 1;
                            transferred.finalize()?;
                        }
                        if self.is_novel(&transferred.config)? {
                            self.seen_fingerprints
                                .insert(transferred.config.structural_fingerprint()?);
                            return Ok(transferred);
                        }
                    }
                }
            }

            for rung in [0i64, 1, 2] {
                if rung >= 1 && !allow_gpu {
                    break;
                }
                if let Some(prom) = self.asha.promotable(rung) {
                    let child = self.asha.promote(&prom)?;
                    if (allow_gpu || !child.config.requires_gpu_backbone())
                        && self.is_novel(&child.config)?
                    {
                        self.seen_fingerprints
                            .insert(child.config.structural_fingerprint()?);
                        return Ok(child);
                    }
                }
            }

            let elites = {
                let e = self.archive.elites();
                if e.is_empty() {
                    evaled.clone()
                } else {
                    e
                }
            };
            let mut brood = Vec::new();
            for _ in 0..32 {
                let p1 = &elites[self.rng.rand_index(elites.len())];
                let cand = if elites.len() >= 2 && self.rng.next_f64() < 0.30 {
                    let p2 = &elites[self.rng.rand_index(elites.len())];
                    if p2.genome_id != p1.genome_id && p2.config.backbone == p1.config.backbone {
                        spawn_crossover_genome(p1, p2, &mut self.rng, &self.strategy)?
                    } else {
                        spawn_mutated_genome(p1, &mut self.rng, &self.strategy, false)?
                    }
                } else {
                    spawn_mutated_genome(p1, &mut self.rng, &self.strategy, false)?
                };
                if (!allow_gpu && cand.config.requires_gpu_backbone())
                    || !self.is_novel(&cand.config)?
                {
                    continue;
                }
                brood.push(cand);
            }
            if !brood.is_empty() {
                if self.strategy == "hanzo_hybrid" {
                    let obs_x: Vec<Vec<f64>> = evaled
                        .iter()
                        .map(|g| g.config.to_feature_vector())
                        .collect();
                    let obs_y: Vec<f64> = evaled.iter().map(|g| g.fitness.primary_score).collect();
                    let cand_x: Vec<Vec<f64>> =
                        brood.iter().map(|b| b.config.to_feature_vector()).collect();
                    let eis = gp_matern52_ei(&obs_x, &obs_y, &cand_x, 1e-4, 0.002);
                    let best_idx = (0..brood.len())
                        .max_by(|&a, &b| {
                            eis[a]
                                .partial_cmp(&eis[b])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .unwrap_or(0);
                    let winner = brood.swap_remove(best_idx);
                    self.seen_fingerprints
                        .insert(winner.config.structural_fingerprint()?);
                    return Ok(winner);
                }
                let winner = brood.swap_remove(0);
                self.seen_fingerprints
                    .insert(winner.config.structural_fingerprint()?);
                return Ok(winner);
            }
        }

        let mut fallback = self.random_config(!allow_gpu, allow_gpu);
        fallback.lr = round_dec(fallback.lr * (1.0 + 1e-3 * (self.history.len() as f64)), 8);
        self.seen_fingerprints
            .insert(fallback.structural_fingerprint()?);
        self.wrap_seed(fallback, "fallback_explore")
    }
}

/// Controlled head-to-head search efficiency metrics under matched resource budgets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StrategyComparisonMetrics {
    pub strategy: String,
    pub population: String,
    pub benchmark: String,
    pub trials_evaluated: i64,
    pub generations_reached: i64,
    pub validated_improvements: i64,
    pub advancement_gate_passes: i64,
    pub best_score: f64,
    pub baseline_score: f64,
    pub jev_ref: f64,
    pub margin_vs_jev: f64,
    pub total_gpu_seconds: f64,
    pub total_cpu_seconds: f64,
    pub total_wall_seconds: f64,
    pub improvements_per_gpu_hour: f64,
    pub improvements_per_compute_hour: f64,
    pub qd_diversity_score: f64,
    pub niches_filled: i64,
    pub pareto_size: i64,
    pub transfer_attempts: i64,
    pub transfer_improvements: i64,
    pub transfer_yield: f64,
    pub time_to_first_improvement_sec: Option<f64>,
    pub gpu_sec_to_first_improvement: Option<f64>,
}

impl StrategyComparisonMetrics {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }
}

pub fn summarize_strategy_run(
    strategy: &str,
    population: &str,
    benchmark: &str,
    genomes: &[GenomeRecord],
    baseline_score: f64,
    jev_ref: f64,
    gate: Option<&AdvancementGate>,
    min_improvement_delta: f64,
) -> Result<StrategyComparisonMetrics> {
    let evaled: Vec<&GenomeRecord> = genomes.iter().filter(|g| g.evaluated).collect();
    let mut archive = MapElitesArchive::default();
    for g in &evaled {
        archive.insert((*g).clone());
    }
    let owned: Vec<GenomeRecord> = evaled.iter().map(|g| (*g).clone()).collect();
    let p_front = pareto_frontier(&owned);

    let mut running_best = baseline_score;
    let mut validated_imps = 0i64;
    let mut gate_passes = 0i64;
    let mut cum_wall = 0.0;
    let mut cum_gpu = 0.0;
    let mut first_wall = None;
    let mut first_gpu = None;
    let mut transfer_attempts = 0i64;
    let mut transfer_imps = 0i64;

    for g in &evaled {
        cum_wall += g.fitness.wall_seconds.max(0.0);
        cum_gpu += g.fitness.gpu_seconds.max(0.0);
        let is_transfer = g.operator.starts_with("gene_transfer:");
        if is_transfer {
            transfer_attempts += 1;
        }
        if g.fitness.primary_score >= baseline_score + min_improvement_delta
            && g.fitness.primary_score > running_best + 1e-6
        {
            validated_imps += 1;
            running_best = g.fitness.primary_score;
            if first_wall.is_none() {
                first_wall = Some(round_dec(cum_wall, 4));
                first_gpu = Some(round_dec(cum_gpu, 4));
            }
            if is_transfer {
                transfer_imps += 1;
            }
        } else if is_transfer && g.fitness.primary_score >= baseline_score + min_improvement_delta {
            transfer_imps += 1;
        }
        if let Some(gt) = gate {
            if gt.check(&g.fitness, None, None)?.passed {
                gate_passes += 1;
            }
        }
    }

    let total_cpu: f64 = evaled.iter().map(|g| g.fitness.cpu_seconds.max(0.0)).sum();
    let best_score = evaled
        .iter()
        .map(|g| g.fitness.primary_score)
        .fold(baseline_score, f64::max);
    let max_gen = evaled.iter().map(|g| g.generation).max().unwrap_or(0);

    let gpu_hours = cum_gpu / 3600.0;
    let eff_hours = (gpu_hours + 0.1 * (total_cpu / 3600.0)).max(1e-6);
    let imp_per_gpu_h = if gpu_hours > 1e-6 {
        validated_imps as f64 / gpu_hours
    } else {
        validated_imps as f64 / eff_hours
    };
    let imp_per_eff_h = validated_imps as f64 / eff_hours;
    let t_yield = if transfer_attempts > 0 {
        transfer_imps as f64 / (transfer_attempts as f64)
    } else {
        0.0
    };

    Ok(StrategyComparisonMetrics {
        strategy: strategy.to_string(),
        population: population.to_string(),
        benchmark: benchmark.to_string(),
        trials_evaluated: evaled.len() as i64,
        generations_reached: max_gen,
        validated_improvements: validated_imps,
        advancement_gate_passes: gate_passes,
        best_score: round_dec(best_score, 6),
        baseline_score: round_dec(baseline_score, 6),
        jev_ref: round_dec(jev_ref, 6),
        margin_vs_jev: round_dec(best_score - jev_ref, 6),
        total_gpu_seconds: round_dec(cum_gpu, 4),
        total_cpu_seconds: round_dec(total_cpu, 4),
        total_wall_seconds: round_dec(cum_wall, 4),
        improvements_per_gpu_hour: round_dec(imp_per_gpu_h, 4),
        improvements_per_compute_hour: round_dec(imp_per_eff_h, 4),
        qd_diversity_score: round_dec(archive.qd_score(), 6),
        niches_filled: archive.cells.len() as i64,
        pareto_size: p_front.len() as i64,
        transfer_attempts,
        transfer_improvements: transfer_imps,
        transfer_yield: round_dec(t_yield, 4),
        time_to_first_improvement_sec: first_wall,
        gpu_sec_to_first_improvement: first_gpu,
    })
}

/// Durable multi-population store backed by `ResearchWal`, atomic JSON snapshots, leases, and `hanzoai/tasks`.
pub struct PopulationLedger {
    pub root: PathBuf,
    pub wal: ResearchWal,
    pub populations: BTreeMap<String, BTreeMap<String, GenomeRecord>>,
    pub dead_ends: Vec<DeadEndEntry>,
}

impl PopulationLedger {
    pub fn open(root_dir: impl AsRef<Path>, worker_id: &str) -> Result<Self> {
        let root = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let wal = ResearchWal::open_worker(&root, "kai-evolution", worker_id)?;
        let mut populations = BTreeMap::new();
        for &p in POPULATIONS {
            let mut map = BTreeMap::new();
            let snap = root.join(format!("population_{p}.json"));
            if snap.is_file() {
                let raw: Value = serde_json::from_slice(&fs::read(&snap)?)?;
                if let Some(arr) = raw.get("genomes").and_then(Value::as_array) {
                    for row in arr {
                        let g: GenomeRecord = serde_json::from_value(row.clone())?;
                        map.insert(g.genome_id.clone(), g);
                    }
                }
            }
            populations.insert(p.to_string(), map);
        }
        let mut dead_ends = Vec::new();
        let dp = root.join("dead_ends.json");
        if dp.is_file() {
            let raw: Value = serde_json::from_slice(&fs::read(&dp)?)?;
            if let Some(arr) = raw.get("dead_ends").and_then(Value::as_array) {
                for row in arr {
                    dead_ends.push(serde_json::from_value(row.clone())?);
                }
            }
        }
        Ok(Self {
            root,
            wal,
            populations,
            dead_ends,
        })
    }

    fn persist_population(&self, population: &str) -> Result<()> {
        let map = self
            .populations
            .get(population)
            .ok_or_else(|| Error::Message(format!("Unknown population {population}")))?;
        let rows: Vec<&GenomeRecord> = map.values().collect();
        let bytes = serde_json::to_vec_pretty(&json!({
            "population": population,
            "count": rows.len(),
            "genomes": rows,
        }))?;
        let target = self.root.join(format!("population_{population}.json"));
        let tmp = self.root.join(format!("population_{population}.json.tmp"));
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &target)?;
        Ok(())
    }

    pub fn record_genome(&mut self, mut genome: GenomeRecord) -> Result<GenomeRecord> {
        genome.finalize()?;
        if !self.populations.contains_key(&genome.population) {
            return Err(Error::Message(format!(
                "Unknown population {}",
                genome.population
            )));
        }
        let dig = genome.digest()?;
        self.wal.append(
            "genome_recorded",
            &json!({
                "genome_id": genome.genome_id,
                "digest": dig,
                "genome": genome,
            }),
        )?;
        let pop = genome.population.clone();
        self.populations
            .get_mut(&pop)
            .unwrap()
            .insert(genome.genome_id.clone(), genome.clone());
        self.persist_population(&pop)?;

        if matches!(genome.verdict.as_str(), "refuted" | "dead_end" | "failed") {
            let sfp = genome.config.structural_fingerprint()?;
            let de = DeadEndEntry {
                experiment_id: genome.genome_id.clone(),
                study: format!("evo:{}:{}", genome.population, genome.benchmark),
                repo: String::new(),
                commit: String::new(),
                backend: if genome.config.requires_gpu_backbone() {
                    "CUDA".into()
                } else {
                    "CPU".into()
                },
                shapes: vec![genome.config.family.clone(), sfp[..16].to_string()],
                failure_diagnosis: if genome.notes.is_empty() {
                    format!(
                        "verdict={} score={:.4}",
                        genome.verdict, genome.fitness.primary_score
                    )
                } else {
                    genome.notes.clone()
                },
                next_hypothesis: "Avoid duplicate structural fingerprint; mutate orthogonal locus"
                    .into(),
                recorded_at: now(),
            };
            self.dead_ends.push(de);
            let dp = self.root.join("dead_ends.json");
            let tmp = self.root.join("dead_ends.json.tmp");
            fs::write(
                &tmp,
                serde_json::to_vec_pretty(&json!({"dead_ends": self.dead_ends}))?,
            )?;
            fs::rename(&tmp, &dp)?;
        }
        Ok(genome)
    }

    pub fn dispatch_via_tasks(
        &mut self,
        client: &Research,
        mut genome: GenomeRecord,
        command: Vec<String>,
        target: &str,
        lease_manager: Option<&CloudLeaseManager>,
    ) -> Result<Value> {
        genome.finalize()?;
        if let Some(lm) = lease_manager {
            let outcome = lm.acquire_lease(&genome.population, &genome.genome_id, 3600)?;
            if outcome.lease.is_none() {
                return Ok(json!({
                    "dispatched": false,
                    "reason": "lease_held_by_peer",
                    "holder": outcome.holder_worker_id,
                }));
            }
        }
        let payload = json!({
            "genome_id": genome.genome_id,
            "digest": genome.digest()?,
            "population": genome.population,
            "benchmark": genome.benchmark,
            "command": command,
        });
        let opts = TaskDispatchOptions {
            job_id: Some(format!("evo-{}", genome.genome_id)),
            target: if target.is_empty() {
                None
            } else {
                Some(target.to_string())
            },
            required_backend: Some(if genome.config.requires_gpu_backbone() {
                "CUDA".into()
            } else {
                "CPU".into()
            }),
            ..TaskDispatchOptions::default()
        };
        let resp = client.dispatch_task(&payload, &opts)?;
        self.wal.append(
            "genome_dispatched",
            &json!({"genome_id": genome.genome_id, "target": target}),
        )?;
        Ok(json!({"dispatched": true, "task": resp}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_known_vectors() {
        let mut rng = SplitMix64::new(20261128);
        assert_eq!(rng.next_u64(), 9673600648236664131);
        assert_eq!(rng.next_u64(), 2523342066295045869);
    }

    #[test]
    fn canonical_genome_digest_and_operators() {
        let cfg = GenomeConfig::default();
        let dig = cfg.digest().unwrap();
        assert_eq!(
            dig,
            "1a7b6167d88afe5d6d62f78adbf805ca3b55a55a371b9574cc18118044f9c277"
        );

        let mut g0 = GenomeRecord {
            genome_id: "gen00-g00-fixed".into(),
            population: "sentiment".into(),
            benchmark: "rotten_tomatoes".into(),
            generation: 0,
            config: cfg,
            fitness: FitnessMetrics {
                primary_score: 0.915,
                jev_ref: 0.933396,
                margin_vs_jev: -0.018396,
                evaluated_n: 659,
                cpu_seconds: 1.25,
                wall_seconds: 1.25,
                ..FitnessMetrics::default()
            },
            evaluated: true,
            verdict: "promising".into(),
            created_at: "2026-11-28T04:00:00Z".into(),
            ..GenomeRecord::default()
        };
        g0.finalize().unwrap();
        assert_eq!(
            g0.digest().unwrap(),
            "58ed5a54711c4a9638903967492d488e3a1f3ab4a81150fab61be4e6d5d6b84f"
        );

        // Sub-Jev gate must NEVER pass
        let gate = AdvancementGate {
            gate_id: "rt_gate".into(),
            benchmark: "rotten_tomatoes".into(),
            jev_ref: 0.933396,
            min_margin_above_jev: 0.002,
            z_sampling: 1.0,
            shift_margin: 0.0,
            require_lockbox: true,
            require_unexposed_sealed: true,
        };
        assert!(gate.threshold(659) > 0.933396);
        let dec = gate.check(&g0.fitness, None, None).unwrap();
        assert!(!dec.passed);

        // Sealed contamination must be rejected
        let mut bad = GenomeRecord {
            lineage: LineagePolicy::root(DataPurpose::SealedEval, false),
            ..GenomeRecord::default()
        };
        assert!(bad.finalize().is_err());
    }

    #[test]
    fn all_six_strategies_propose_and_summarize() {
        for &strat in SEARCH_STRATEGIES {
            let mut eng =
                SearchStrategyEngine::new(strat, "sentiment", "imdb", "kai-2.0-s3", 42).unwrap();
            let mut trace = Vec::new();
            for step in 0..8 {
                let mut cand = eng.propose_one(true).unwrap();
                cand.evaluated = true;
                cand.fitness.primary_score = 0.94 + 0.004 * (step as f64);
                cand.fitness.jev_ref = 0.9652;
                cand.fitness.margin_vs_jev = cand.fitness.primary_score - 0.9652;
                cand.fitness.evaluated_n = 1000;
                cand.fitness.cpu_seconds = 1.5;
                cand.fitness.wall_seconds = 1.5;
                cand.verdict = "proven".into();
                eng.observe(cand.clone()).unwrap();
                trace.push(cand);
            }
            let summary = summarize_strategy_run(
                strat,
                "sentiment",
                "imdb",
                &trace,
                0.94,
                0.9652,
                None,
                0.001,
            )
            .unwrap();
            assert_eq!(summary.trials_evaluated, 8);
            assert!(summary.validated_improvements >= 1);
            assert!(summary.niches_filled >= 1);
        }
    }
}
