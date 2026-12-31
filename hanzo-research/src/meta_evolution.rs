//! Evolution II & III + Section 5 Scientific Fitness Accounting (`hanzo_research::meta_evolution`).
//!
//! The Rust peer of `hanzo_research.meta_evolution` (Python). Every wire record
//! (`CostAccounting`, `ScientificFitnessSummary`, `OperatorArmStats`,
//! `ImmutableEvaluatorSeal`, `MetaStrategyGenome`, `TypedExecutableCandidate`,
//! `EcosystemAllocation`) shares exact field names, defaults, and RFC 8785 canonical JSON
//! SHA-256 digests (`digest()`) with the Python SDK.

use crate::canonical::rfc8785_digest;
use crate::evolution::{
    pareto_frontier, seed_genome_templates, AdvancementGate, GenomeConfig, GenomeRecord,
    MapElitesArchive, PopulationLedger, SearchStrategyEngine, SplitMix64, POPULATIONS,
    SEARCH_STRATEGIES,
};
use crate::lineage::ContaminationError;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const EVALUATION_TIERS: &[&str] = &[
    "training",
    "search_development",
    "independent_validation",
    "sealed_lockbox",
    "fresh_ood_challenge",
];

pub const EXECUTABLE_DOMAINS: &[&str] = &[
    "kai_inference_policy",
    "cuda_kernel",
    "vulkan_kernel",
    "quantization_policy",
    "zen_router",
    "enso_scheduler",
    "vfs_cache_policy",
];

pub const SURROGATE_KINDS: &[&str] = &["gp_matern52", "linear_ard", "rf_bootstrap", "none"];

const DEFAULT_OPERATOR_LOCI: &[&str] = &[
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
    "adaptation",
];

fn round_dec(x: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (x * f).round() / f
}

/// Enforces Section 2 Lockbox Hygiene: intermediate search genomes must NEVER carry `lockbox_score`.
pub fn assert_no_lockbox_in_search(genome: &GenomeRecord) -> Result<()> {
    if genome.fitness.lockbox_score.is_some() {
        return Err(Error::Lineage(
            ContaminationError::StageRejectedContamination {
                message: format!(
                    "Lockbox hygiene violation on genome {:?}: `lockbox_score` must be None during evolutionary search (`search_development` tier).",
                    genome.genome_id
                ),
            },
        ));
    }
    Ok(())
}

/// Full marginal and end-to-end resource accounting (including teacher, cache, failures, and preemptions).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CostAccounting {
    pub marginal_gpu_seconds: f64,
    pub marginal_cpu_seconds: f64,
    pub marginal_wall_seconds: f64,
    pub teacher_gpu_seconds: f64,
    pub repr_cache_gpu_seconds: f64,
    pub preprocessing_cpu_seconds: f64,
    pub failed_gpu_seconds: f64,
    pub interrupted_gpu_seconds: f64,
    pub cache_storage_bytes: i64,
    pub checkpoint_storage_bytes: i64,
}

impl CostAccounting {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }

    pub fn total_end_to_end_gpu_seconds(&self) -> f64 {
        round_dec(
            self.marginal_gpu_seconds.max(0.0)
                + self.teacher_gpu_seconds.max(0.0)
                + self.repr_cache_gpu_seconds.max(0.0)
                + self.failed_gpu_seconds.max(0.0)
                + self.interrupted_gpu_seconds.max(0.0),
            4,
        )
    }

    pub fn marginal_compute_hours(&self) -> f64 {
        let gpu_h = self.marginal_gpu_seconds.max(0.0) / 3600.0;
        let cpu_h = self.marginal_cpu_seconds.max(0.0) / 3600.0;
        (gpu_h + 0.1 * cpu_h).max(1e-6)
    }

    pub fn end_to_end_compute_hours(&self) -> f64 {
        let gpu_h = self.total_end_to_end_gpu_seconds() / 3600.0;
        let cpu_h =
            (self.marginal_cpu_seconds.max(0.0) + self.preprocessing_cpu_seconds.max(0.0)) / 3600.0;
        (gpu_h + 0.1 * cpu_h).max(1e-6)
    }
}

/// Exact 2D dominated hypervolume in normalized `(quality_gain, compute_efficiency)` `[0, 1]^2` space.
pub fn pareto_hypervolume_2d(
    genomes: &[GenomeRecord],
    baseline_score: f64,
    max_compute_seconds: f64,
) -> f64 {
    let denom_q = (1.0 - baseline_score).max(1e-4);
    let denom_c = max_compute_seconds.max(1.0);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for g in genomes {
        if !g.evaluated {
            continue;
        }
        let q = ((g.fitness.primary_score - baseline_score) / denom_q).clamp(0.0, 1.0);
        let eff_sec = g.fitness.gpu_seconds.max(0.0) + 0.1 * g.fitness.cpu_seconds.max(0.0);
        let e = (1.0 - (eff_sec / denom_c)).clamp(0.0, 1.0);
        if q > 0.0 && e > 0.0 {
            pts.push((q, e));
        }
    }
    if pts.is_empty() {
        return 0.0;
    }
    pts.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    let mut hv = 0.0;
    let mut max_e = 0.0;
    for (q, e) in pts {
        if e > max_e {
            hv += q * (e - max_e);
            max_e = e;
        }
    }
    round_dec(hv, 6)
}

/// All 9 Section 5 scientific discovery metrics + full marginal & end-to-end cost accounting.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScientificFitnessSummary {
    pub strategy: String,
    pub population: String,
    pub benchmark: String,
    pub best_search_dev_score: f64,
    pub best_qualified_fitness: f64,
    pub pareto_hypervolume: f64,
    pub regret: f64,
    pub time_to_threshold_sec: Option<f64>,
    pub marginal_compute_to_threshold_hours: Option<f64>,
    pub end_to_end_compute_to_threshold_hours: Option<f64>,
    pub diversity_coverage: f64,
    pub useful_niches: i64,
    pub transfer_yield: f64,
    pub transfer_gain_magnitude: f64,
    pub reproducibility_rate: f64,
    pub marginal_research_yield: f64,
    pub end_to_end_research_yield: f64,
    pub cost: CostAccounting,
}

impl ScientificFitnessSummary {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_scientific_fitness(
    strategy: &str,
    population: &str,
    benchmark: &str,
    genomes: &[GenomeRecord],
    baseline_val_score: f64,
    target_threshold: f64,
    independent_val_scores: Option<&BTreeMap<String, f64>>,
    replicated_finalist_flags: Option<&[bool]>,
    shared_overhead: Option<&CostAccounting>,
    max_compute_seconds: f64,
    min_improvement_delta: f64,
    global_best_qualified: Option<f64>,
) -> ScientificFitnessSummary {
    let evaled: Vec<&GenomeRecord> = genomes.iter().filter(|g| g.evaluated).collect();
    let marg_gpu: f64 = evaled.iter().map(|g| g.fitness.gpu_seconds.max(0.0)).sum();
    let marg_cpu: f64 = evaled.iter().map(|g| g.fitness.cpu_seconds.max(0.0)).sum();
    let marg_wall: f64 = evaled.iter().map(|g| g.fitness.wall_seconds.max(0.0)).sum();
    let failed_gpu: f64 = genomes
        .iter()
        .filter(|g| g.verdict == "failed")
        .map(|g| g.fitness.gpu_seconds.max(0.0))
        .sum();
    let interrupted_gpu: f64 = genomes
        .iter()
        .filter(|g| g.verdict == "interrupted")
        .map(|g| g.fitness.gpu_seconds.max(0.0))
        .sum();
    let ckpt_bytes: i64 = evaled.iter().map(|g| g.fitness.artifact_bytes.max(0)).sum();

    let default_oh = CostAccounting::default();
    let oh = shared_overhead.unwrap_or(&default_oh);
    let cost = CostAccounting {
        marginal_gpu_seconds: round_dec(marg_gpu, 4),
        marginal_cpu_seconds: round_dec(marg_cpu, 4),
        marginal_wall_seconds: round_dec(marg_wall, 4),
        teacher_gpu_seconds: round_dec(oh.teacher_gpu_seconds, 4),
        repr_cache_gpu_seconds: round_dec(oh.repr_cache_gpu_seconds, 4),
        preprocessing_cpu_seconds: round_dec(oh.preprocessing_cpu_seconds, 4),
        failed_gpu_seconds: round_dec(oh.failed_gpu_seconds + failed_gpu, 4),
        interrupted_gpu_seconds: round_dec(oh.interrupted_gpu_seconds + interrupted_gpu, 4),
        cache_storage_bytes: oh.cache_storage_bytes,
        checkpoint_storage_bytes: oh.checkpoint_storage_bytes + ckpt_bytes,
    };

    let best_dev = evaled
        .iter()
        .map(|g| g.fitness.primary_score)
        .fold(baseline_val_score, f64::max);

    let mut qual_candidates: Vec<f64> = Vec::new();
    if let Some(vm) = independent_val_scores {
        qual_candidates.extend(vm.values().copied());
    }
    for g in &evaled {
        if let Some(&v) = g.fitness.per_task_scores.get("independent_val") {
            qual_candidates.push(v);
        }
    }
    let best_qualified = if qual_candidates.is_empty() {
        best_dev
    } else {
        qual_candidates
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
    };

    let owned_evaled: Vec<GenomeRecord> = evaled.iter().map(|g| (*g).clone()).collect();
    let hv = pareto_hypervolume_2d(&owned_evaled, baseline_val_score, max_compute_seconds);
    let ref_best = best_qualified.max(global_best_qualified.unwrap_or(best_qualified));
    let regret = (ref_best - best_qualified).max(0.0);

    let mut t_to_thr = None;
    let mut marg_h_to_thr = None;
    let mut e2e_h_to_thr = None;
    let mut cum_wall = 0.0;
    let mut cum_gpu = 0.0;
    let mut cum_cpu = 0.0;
    let fixed_e2e_h = (oh.teacher_gpu_seconds
        + oh.repr_cache_gpu_seconds
        + oh.failed_gpu_seconds
        + oh.interrupted_gpu_seconds)
        / 3600.0
        + 0.1 * (oh.preprocessing_cpu_seconds / 3600.0);

    for g in &evaled {
        cum_wall += g.fitness.wall_seconds.max(0.0);
        cum_gpu += g.fitness.gpu_seconds.max(0.0);
        cum_cpu += g.fitness.cpu_seconds.max(0.0);
        let g_qual = independent_val_scores
            .and_then(|m| m.get(&g.genome_id).copied())
            .or_else(|| g.fitness.per_task_scores.get("independent_val").copied())
            .unwrap_or(g.fitness.primary_score);
        if t_to_thr.is_none() && g_qual >= target_threshold {
            t_to_thr = Some(round_dec(cum_wall, 4));
            let mh = (cum_gpu / 3600.0) + 0.1 * (cum_cpu / 3600.0);
            marg_h_to_thr = Some(round_dec(mh, 6));
            e2e_h_to_thr = Some(round_dec(fixed_e2e_h + mh, 6));
        }
    }

    let mut archive = MapElitesArchive::default();
    for g in &evaled {
        archive.insert((*g).clone());
    }
    let useful = archive
        .cells
        .values()
        .filter(|c| c.genome.fitness.primary_score >= baseline_val_score + min_improvement_delta)
        .count() as i64;
    let div_cov = (useful as f64) / (MapElitesArchive::TOTAL_NICHES as f64);

    let mut tx_attempts = 0i64;
    let mut tx_succ = 0i64;
    let mut tx_gain_sum = 0.0;
    for g in &evaled {
        if g.operator.starts_with("gene_transfer:") || g.operator.starts_with("migrate:") {
            tx_attempts += 1;
            let gain = g.fitness.primary_score - baseline_val_score;
            if gain >= min_improvement_delta {
                tx_succ += 1;
                tx_gain_sum += gain;
            }
        }
    }
    let tx_yield = if tx_attempts > 0 {
        (tx_succ as f64) / (tx_attempts as f64)
    } else {
        0.0
    };

    let repro_rate = match replicated_finalist_flags {
        Some(flags) if !flags.is_empty() => {
            (flags.iter().filter(|&&b| b).count() as f64) / (flags.len() as f64)
        }
        _ => {
            if evaled.is_empty() {
                0.0
            } else {
                1.0
            }
        }
    };

    let validated_gain = (best_qualified - baseline_val_score).max(0.0);
    let marg_yield = validated_gain / cost.marginal_compute_hours();
    let e2e_yield = validated_gain / cost.end_to_end_compute_hours();

    ScientificFitnessSummary {
        strategy: strategy.to_string(),
        population: population.to_string(),
        benchmark: benchmark.to_string(),
        best_search_dev_score: round_dec(best_dev, 6),
        best_qualified_fitness: round_dec(best_qualified, 6),
        pareto_hypervolume: round_dec(hv, 6),
        regret: round_dec(regret, 6),
        time_to_threshold_sec: t_to_thr,
        marginal_compute_to_threshold_hours: marg_h_to_thr,
        end_to_end_compute_to_threshold_hours: e2e_h_to_thr,
        diversity_coverage: round_dec(div_cov, 6),
        useful_niches: useful,
        transfer_yield: round_dec(tx_yield, 6),
        transfer_gain_magnitude: round_dec(tx_gain_sum, 6),
        reproducibility_rate: round_dec(repro_rate, 6),
        marginal_research_yield: round_dec(marg_yield, 6),
        end_to_end_research_yield: round_dec(e2e_yield, 6),
        cost,
    }
}

pub fn assign_strategy_regrets(
    summaries: &[ScientificFitnessSummary],
) -> Vec<ScientificFitnessSummary> {
    if summaries.is_empty() {
        return Vec::new();
    }
    let global_best = summaries
        .iter()
        .map(|s| s.best_qualified_fitness)
        .fold(f64::NEG_INFINITY, f64::max);
    summaries
        .iter()
        .map(|s| {
            let mut c = s.clone();
            c.regret = round_dec((global_best - c.best_qualified_fitness).max(0.0), 6);
            c
        })
        .collect()
}

pub fn seed_population_templates(population: &str, backbone: &str) -> Vec<GenomeConfig> {
    match population {
        "evidence_reasoning" => vec![
            GenomeConfig {
                backbone: backbone.into(),
                family: "G02".into(),
                adaptation: "mlp_reader".into(),
                layer_pool_mode: "cls_plus_mean".into(),
                reader_hidden: 512,
                max_len: 768,
                lr: 2e-3,
                epochs: 18,
                fidelity_rung: 1,
                use_cached_repr: true,
                ..GenomeConfig::default()
            },
            GenomeConfig {
                backbone: backbone.into(),
                family: "G05".into(),
                adaptation: "lora".into(),
                lora_rank: 16,
                layer_pool_mode: "learned_softmax".into(),
                max_len: 768,
                supervision: "hybrid".into(),
                kd_alpha: 0.5,
                lr: 1.5e-4,
                epochs: 3,
                batch_size: 16,
                use_cached_repr: false,
                fidelity_rung: 2,
                ..GenomeConfig::default()
            },
        ],
        "multilingual" => {
            let ml_bb = if backbone.is_empty() {
                "kai-1.9-cand29"
            } else {
                backbone
            };
            vec![
                GenomeConfig {
                    backbone: ml_bb.into(),
                    family: "G05".into(),
                    adaptation: "lora".into(),
                    lora_rank: 16,
                    multitask: true,
                    max_len: 384,
                    lr: 2e-4,
                    epochs: 3,
                    batch_size: 16,
                    use_cached_repr: false,
                    fidelity_rung: 2,
                    ..GenomeConfig::default()
                },
                GenomeConfig {
                    backbone: "kai-2.0-s3".into(),
                    family: "G05".into(),
                    adaptation: "lora".into(),
                    lora_rank: 16,
                    max_len: 512,
                    lr: 1.5e-4,
                    epochs: 3,
                    batch_size: 16,
                    use_cached_repr: false,
                    fidelity_rung: 2,
                    ..GenomeConfig::default()
                },
            ]
        }
        _ => seed_genome_templates(backbone),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OperatorArmStats {
    pub operator: String,
    pub pulls: i64,
    pub validated_gains: f64,
    pub compute_seconds: f64,
}

impl OperatorArmStats {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }
}

#[derive(Debug, Clone)]
pub struct OperatorBandit {
    pub exploration_c: f64,
    pub arms: BTreeMap<String, OperatorArmStats>,
    pub total_pulls: i64,
}

impl Default for OperatorBandit {
    fn default() -> Self {
        Self::new(DEFAULT_OPERATOR_LOCI, 0.35)
    }
}

impl OperatorBandit {
    pub fn new(operators: &[&str], exploration_c: f64) -> Self {
        let mut arms = BTreeMap::new();
        for &op in operators {
            arms.insert(
                op.to_string(),
                OperatorArmStats {
                    operator: op.to_string(),
                    ..OperatorArmStats::default()
                },
            );
        }
        Self {
            exploration_c: exploration_c.max(0.01),
            arms,
            total_pulls: 0,
        }
    }

    pub fn record(&mut self, operator_tag: &str, gain_vs_parent: f64, compute_seconds: f64) {
        let locus = if let Some(rest) = operator_tag.strip_prefix("mutate:") {
            rest
        } else {
            operator_tag.split(':').next().unwrap_or(operator_tag)
        };
        let arm = self
            .arms
            .entry(locus.to_string())
            .or_insert_with(|| OperatorArmStats {
                operator: locus.to_string(),
                ..OperatorArmStats::default()
            });
        arm.pulls += 1;
        arm.validated_gains = round_dec(arm.validated_gains + gain_vs_parent.max(0.0), 8);
        arm.compute_seconds = round_dec(arm.compute_seconds + compute_seconds.max(0.01), 4);
        self.total_pulls += 1;
    }

    pub fn select_locus(&self, rng: &mut SplitMix64, allowed: Option<&[&str]>) -> String {
        let candidates: Vec<String> = match allowed {
            Some(a) if !a.is_empty() => a.iter().map(|s| (*s).to_string()).collect(),
            _ => self.arms.keys().cloned().collect(),
        };
        let unpulled: Vec<&String> = candidates
            .iter()
            .filter(|c| self.arms.get(*c).map(|s| s.pulls).unwrap_or(0) == 0)
            .collect();
        if !unpulled.is_empty() {
            return unpulled[rng.rand_index(unpulled.len())].clone();
        }
        let log_n = (self.total_pulls.max(2) as f64).ln();
        let mut best_op = candidates[0].clone();
        let mut best_ucb = f64::NEG_INFINITY;
        for op in &candidates {
            let pulls = self.arms.get(op).map(|s| s.pulls).unwrap_or(1).max(1) as f64;
            let gains = self.arms.get(op).map(|s| s.validated_gains).unwrap_or(0.0);
            let ucb = (gains / pulls) + self.exploration_c * (log_n / pulls).sqrt();
            if ucb > best_ucb {
                best_ucb = ucb;
                best_op = op.clone();
            }
        }
        best_op
    }

    pub fn normalized_weights(&self) -> BTreeMap<String, f64> {
        let mut raw = BTreeMap::new();
        let mut tot = 0.0;
        for (op, st) in &self.arms {
            let v = (st.validated_gains / (st.pulls.max(1) as f64)) + 0.01;
            raw.insert(op.clone(), v);
            tot += v;
        }
        if tot <= 0.0 {
            tot = 1.0;
        }
        raw.into_iter()
            .map(|(k, v)| (k, round_dec(v / tot, 6)))
            .collect()
    }
}

/// Cryptographic seal preventing Evolution-II meta-strategies from mutating gates, lockboxes, or budgets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImmutableEvaluatorSeal {
    pub seal_id: String,
    pub gate_digest: String,
    pub max_trials: i64,
    pub max_gpu_seconds: f64,
    pub lockbox_policy: String,
}

impl Default for ImmutableEvaluatorSeal {
    fn default() -> Self {
        Self {
            seal_id: String::new(),
            gate_digest: String::new(),
            max_trials: 24,
            max_gpu_seconds: 3600.0,
            lockbox_policy: "once_per_predeclared_finalist".to_string(),
        }
    }
}

impl ImmutableEvaluatorSeal {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }

    pub fn from_gate(
        seal_id: &str,
        gate: &AdvancementGate,
        max_trials: i64,
        max_gpu_seconds: f64,
    ) -> Result<Self> {
        Ok(Self {
            seal_id: seal_id.to_string(),
            gate_digest: gate.digest()?,
            max_trials,
            max_gpu_seconds,
            lockbox_policy: "once_per_predeclared_finalist".to_string(),
        })
    }

    pub fn verify(&self, expected_digest: &str, gate: &AdvancementGate) -> Result<()> {
        if self.lockbox_policy != "once_per_predeclared_finalist" {
            return Err(Error::Lineage(
                ContaminationError::StageRejectedContamination {
                    message: "ImmutableEvaluatorSeal lockbox_policy tampered".into(),
                },
            ));
        }
        if self.gate_digest != gate.digest()? {
            return Err(Error::Lineage(
                ContaminationError::StageRejectedContamination {
                    message: "AdvancementGate mutated during meta-evolution".into(),
                },
            ));
        }
        if self.digest()? != expected_digest {
            return Err(Error::Lineage(
                ContaminationError::StageRejectedContamination {
                    message: "ImmutableEvaluatorSeal digest mismatch".into(),
                },
            ));
        }
        Ok(())
    }
}

/// `EVO-26` (Evolution II): Heritable genome of a research strategy itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetaStrategyGenome {
    pub meta_id: String,
    pub generation: i64,
    pub parent_meta_ids: Vec<String>,
    pub base_paradigm: String,
    pub mutation_prob: f64,
    pub crossover_prob: f64,
    pub population_size: i64,
    pub tournament_size: i64,
    pub diversity_weight: f64,
    pub exploration_xi: f64,
    pub asha_reduction_factor: i64,
    pub migration_prob: f64,
    pub surrogate_kind: String,
    pub info_gain_weight: f64,
    pub operator_weights: BTreeMap<String, f64>,
    pub meta_fitness: f64,
    pub evaluated_tasks: i64,
}

impl Default for MetaStrategyGenome {
    fn default() -> Self {
        Self {
            meta_id: String::new(),
            generation: 0,
            parent_meta_ids: Vec::new(),
            base_paradigm: "hanzo_hybrid".to_string(),
            mutation_prob: 0.70,
            crossover_prob: 0.30,
            population_size: 24,
            tournament_size: 6,
            diversity_weight: 0.25,
            exploration_xi: 0.002,
            asha_reduction_factor: 3,
            migration_prob: 0.15,
            surrogate_kind: "gp_matern52".to_string(),
            info_gain_weight: 0.20,
            operator_weights: BTreeMap::new(),
            meta_fitness: 0.0,
            evaluated_tasks: 0,
        }
    }
}

impl MetaStrategyGenome {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }

    pub fn finalize(&mut self) -> Result<()> {
        if !SEARCH_STRATEGIES.contains(&self.base_paradigm.as_str()) {
            return Err(Error::Message(format!(
                "Unsupported base_paradigm: {}",
                self.base_paradigm
            )));
        }
        if !SURROGATE_KINDS.contains(&self.surrogate_kind.as_str()) {
            return Err(Error::Message(format!(
                "Unsupported surrogate_kind: {}",
                self.surrogate_kind
            )));
        }
        if self.meta_id.is_empty() {
            let mut val = serde_json::to_value(&*self)?;
            if let Some(obj) = val.as_object_mut() {
                obj.remove("meta_id");
                obj.remove("meta_fitness");
                obj.remove("evaluated_tasks");
            }
            let h = rfc8785_digest(&val)?;
            let pref: String = self.base_paradigm.chars().take(8).collect();
            self.meta_id = format!("meta-g{:02}-{}-{}", self.generation, pref, &h[..10]);
        }
        Ok(())
    }
}

pub fn mutate_meta_strategy(
    parent: &MetaStrategyGenome,
    rng: &mut SplitMix64,
) -> Result<MetaStrategyGenome> {
    let mut child = parent.clone();
    child.meta_id.clear();
    child.generation = parent.generation + 1;
    child.parent_meta_ids = vec![parent.meta_id.clone()];
    child.meta_fitness = 0.0;
    child.evaluated_tasks = 0;

    match rng.rand_index(8) {
        0 => {
            let opts = [
                "regularized_evolution",
                "map_elites_asha",
                "bayesian_optimization",
                "hanzo_hybrid",
            ];
            child.base_paradigm = opts[rng.rand_index(opts.len())].to_string();
        }
        1 => {
            let cxs = [0.15, 0.25, 0.35, 0.45, 0.55];
            let cx = cxs[rng.rand_index(cxs.len())];
            child.crossover_prob = cx;
            child.mutation_prob = round_dec(1.0 - cx, 4);
        }
        2 => {
            let pops = [12i64, 16, 24, 32, 48];
            let tourns = [3i64, 4, 6, 8];
            let p_sz = pops[rng.rand_index(pops.len())];
            let t_sz = (p_sz / 2).min(tourns[rng.rand_index(tourns.len())]).max(2);
            child.population_size = p_sz;
            child.tournament_size = t_sz;
        }
        3 => {
            let xis = [0.0005, 0.001, 0.002, 0.005, 0.015, 0.03];
            child.exploration_xi = xis[rng.rand_index(xis.len())];
        }
        4 => {
            let etas = [2i64, 3, 4];
            child.asha_reduction_factor = etas[rng.rand_index(etas.len())];
        }
        5 => {
            let migs = [0.0, 0.10, 0.20, 0.30, 0.40];
            child.migration_prob = migs[rng.rand_index(migs.len())];
        }
        6 => {
            child.surrogate_kind =
                SURROGATE_KINDS[rng.rand_index(SURROGATE_KINDS.len())].to_string();
        }
        _ => {
            let divs = [0.10, 0.25, 0.40, 0.55];
            let igs = [0.05, 0.20, 0.35, 0.50];
            child.diversity_weight = divs[rng.rand_index(divs.len())];
            child.info_gain_weight = igs[rng.rand_index(igs.len())];
        }
    }
    child.finalize()?;
    Ok(child)
}

pub fn crossover_meta_strategies(
    a: &MetaStrategyGenome,
    b: &MetaStrategyGenome,
    rng: &mut SplitMix64,
) -> Result<MetaStrategyGenome> {
    let pick_a_0 = (rng.next_u64() & 1) == 0;
    let pick_a_1 = (rng.next_u64() & 1) == 0;
    let pick_a_2 = (rng.next_u64() & 1) == 0;
    let pick_a_3 = (rng.next_u64() & 1) == 0;
    let pick_a_4 = (rng.next_u64() & 1) == 0;

    let pop_sz = if pick_a_2 {
        a.population_size
    } else {
        b.population_size
    };
    let tourn_sz = (if pick_a_2 {
        a.tournament_size
    } else {
        b.tournament_size
    })
    .min(pop_sz / 2)
    .max(2);

    let mut child = MetaStrategyGenome {
        meta_id: String::new(),
        generation: a.generation.max(b.generation) + 1,
        parent_meta_ids: vec![a.meta_id.clone(), b.meta_id.clone()],
        base_paradigm: if pick_a_0 {
            a.base_paradigm.clone()
        } else {
            b.base_paradigm.clone()
        },
        surrogate_kind: if pick_a_0 {
            a.surrogate_kind.clone()
        } else {
            b.surrogate_kind.clone()
        },
        info_gain_weight: if pick_a_0 {
            a.info_gain_weight
        } else {
            b.info_gain_weight
        },
        mutation_prob: if pick_a_1 {
            a.mutation_prob
        } else {
            b.mutation_prob
        },
        crossover_prob: if pick_a_1 {
            a.crossover_prob
        } else {
            b.crossover_prob
        },
        population_size: pop_sz,
        tournament_size: tourn_sz,
        diversity_weight: if pick_a_2 {
            a.diversity_weight
        } else {
            b.diversity_weight
        },
        exploration_xi: if pick_a_3 {
            a.exploration_xi
        } else {
            b.exploration_xi
        },
        asha_reduction_factor: if pick_a_3 {
            a.asha_reduction_factor
        } else {
            b.asha_reduction_factor
        },
        migration_prob: if pick_a_3 {
            a.migration_prob
        } else {
            b.migration_prob
        },
        operator_weights: if pick_a_4 {
            a.operator_weights.clone()
        } else {
            b.operator_weights.clone()
        },
        meta_fitness: 0.0,
        evaluated_tasks: 0,
    };
    child.finalize()?;
    Ok(child)
}

pub struct MetaEvolutionEngine {
    pub seal: ImmutableEvaluatorSeal,
    pub seal_digest: String,
    pub rng: SplitMix64,
    pub bandit: OperatorBandit,
    pub population: Vec<MetaStrategyGenome>,
}

impl MetaEvolutionEngine {
    pub fn new(seal: ImmutableEvaluatorSeal, seed: u64) -> Result<Self> {
        let seal_digest = seal.digest()?;
        let mut seeds = vec![
            MetaStrategyGenome {
                base_paradigm: "sequential_finetuning".into(),
                mutation_prob: 0.0,
                crossover_prob: 0.0,
                surrogate_kind: "none".into(),
                migration_prob: 0.0,
                ..MetaStrategyGenome::default()
            },
            MetaStrategyGenome {
                base_paradigm: "random_search".into(),
                mutation_prob: 1.0,
                crossover_prob: 0.0,
                surrogate_kind: "none".into(),
                migration_prob: 0.0,
                ..MetaStrategyGenome::default()
            },
            MetaStrategyGenome {
                base_paradigm: "bayesian_optimization".into(),
                mutation_prob: 0.8,
                crossover_prob: 0.2,
                exploration_xi: 0.002,
                surrogate_kind: "gp_matern52".into(),
                migration_prob: 0.0,
                ..MetaStrategyGenome::default()
            },
            MetaStrategyGenome {
                base_paradigm: "regularized_evolution".into(),
                mutation_prob: 0.7,
                crossover_prob: 0.3,
                population_size: 24,
                tournament_size: 6,
                surrogate_kind: "none".into(),
                migration_prob: 0.1,
                ..MetaStrategyGenome::default()
            },
            MetaStrategyGenome {
                base_paradigm: "map_elites_asha".into(),
                mutation_prob: 0.75,
                crossover_prob: 0.25,
                asha_reduction_factor: 3,
                diversity_weight: 0.45,
                surrogate_kind: "none".into(),
                migration_prob: 0.15,
                ..MetaStrategyGenome::default()
            },
            MetaStrategyGenome {
                base_paradigm: "hanzo_hybrid".into(),
                mutation_prob: 0.65,
                crossover_prob: 0.35,
                population_size: 24,
                tournament_size: 6,
                exploration_xi: 0.002,
                asha_reduction_factor: 3,
                migration_prob: 0.25,
                surrogate_kind: "gp_matern52".into(),
                info_gain_weight: 0.25,
                ..MetaStrategyGenome::default()
            },
        ];
        for s in &mut seeds {
            s.finalize()?;
        }
        Ok(Self {
            seal,
            seal_digest,
            rng: SplitMix64::new(seed),
            bandit: OperatorBandit::default(),
            population: seeds,
        })
    }

    pub fn build_search_engine(
        &self,
        meta: &MetaStrategyGenome,
        population: &str,
        benchmark: &str,
        backbone: &str,
        seed: u64,
    ) -> Result<SearchStrategyEngine> {
        let mut eng =
            SearchStrategyEngine::new(&meta.base_paradigm, population, benchmark, backbone, seed)?;
        eng.reg_evo_window = (meta.population_size as usize).max(4);
        eng.reg_evo_tournament = (meta.tournament_size as usize).max(2);
        eng.asha.reduction_factor = (meta.asha_reduction_factor as usize).max(2);
        Ok(eng)
    }

    pub fn score_meta_strategy(
        &self,
        mut meta: MetaStrategyGenome,
        summaries: &[ScientificFitnessSummary],
        gate: &AdvancementGate,
    ) -> Result<MetaStrategyGenome> {
        self.seal.verify(&self.seal_digest, gate)?;
        if summaries.is_empty() {
            return Ok(meta);
        }
        let n = summaries.len() as f64;
        let mean_qual: f64 = summaries
            .iter()
            .map(|s| s.best_qualified_fitness)
            .sum::<f64>()
            / n;
        let mean_hv: f64 = summaries.iter().map(|s| s.pareto_hypervolume).sum::<f64>() / n;
        let mean_yield: f64 = summaries
            .iter()
            .map(|s| (s.end_to_end_research_yield / 0.10).min(1.0))
            .sum::<f64>()
            / n;
        let mean_repro: f64 = summaries
            .iter()
            .map(|s| s.reproducibility_rate)
            .sum::<f64>()
            / n;
        let mean_regret: f64 = summaries.iter().map(|s| s.regret).sum::<f64>() / n;

        let composite = 0.55 * mean_qual + 0.25 * mean_hv + 0.15 * mean_yield + 0.05 * mean_repro
            - 0.15 * mean_regret;
        meta.meta_fitness = round_dec(composite, 6);
        meta.evaluated_tasks = summaries.len() as i64;
        meta.operator_weights = self.bandit.normalized_weights();
        Ok(meta)
    }

    pub fn evolve_next_generation(&mut self, brood_size: usize) -> Result<Vec<MetaStrategyGenome>> {
        let evaluated: Vec<MetaStrategyGenome> = self
            .population
            .iter()
            .filter(|m| m.evaluated_tasks > 0)
            .cloned()
            .collect();
        let pool = if evaluated.len() >= 2 {
            evaluated
        } else {
            self.population.clone()
        };
        let mut seen: BTreeSet<String> =
            self.population.iter().map(|m| m.meta_id.clone()).collect();
        let mut children = Vec::new();
        for _ in 0..(brood_size * 8) {
            if children.len() >= brood_size {
                break;
            }
            let k = pool.len().min(3);
            let p1 = (0..k)
                .map(|_| &pool[self.rng.rand_index(pool.len())])
                .max_by(|a, b| {
                    a.meta_fitness
                        .partial_cmp(&b.meta_fitness)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            let mut child = if pool.len() >= 2 && self.rng.next_f64() < 0.40 {
                let p2 = (0..k)
                    .map(|_| &pool[self.rng.rand_index(pool.len())])
                    .max_by(|a, b| {
                        a.meta_fitness
                            .partial_cmp(&b.meta_fitness)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap();
                if p2.meta_id != p1.meta_id {
                    crossover_meta_strategies(p1, p2, &mut self.rng)?
                } else {
                    mutate_meta_strategy(p1, &mut self.rng)?
                }
            } else {
                mutate_meta_strategy(p1, &mut self.rng)?
            };
            child.operator_weights = self.bandit.normalized_weights();
            child.meta_id.clear();
            child.finalize()?;
            if seen.insert(child.meta_id.clone()) {
                children.push(child.clone());
                self.population.push(child);
            }
        }
        Ok(children)
    }
}

/// Sandboxed, typed executable candidate for kernels, routing, quantization, and schedulers (`EVO-27`, `EVO-28`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TypedExecutableCandidate {
    pub candidate_id: String,
    pub domain: String,
    pub generation: i64,
    pub parent_ids: Vec<String>,
    pub parameters: BTreeMap<String, Value>,
    pub expression_ast: String,
    pub evaluator_seal_digest: String,
    pub sandbox_verified: bool,
    pub correctness_passed: bool,
    pub max_abs_error: f64,
    pub primary_metric: f64,
    pub latency_micros: f64,
    pub memory_bytes: i64,
}

impl Default for TypedExecutableCandidate {
    fn default() -> Self {
        Self {
            candidate_id: String::new(),
            domain: "kai_inference_policy".to_string(),
            generation: 0,
            parent_ids: Vec::new(),
            parameters: BTreeMap::new(),
            expression_ast: String::new(),
            evaluator_seal_digest: String::new(),
            sandbox_verified: false,
            correctness_passed: false,
            max_abs_error: 0.0,
            primary_metric: 0.0,
            latency_micros: 0.0,
            memory_bytes: 0,
        }
    }
}

impl TypedExecutableCandidate {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }

    pub fn finalize(&mut self) -> Result<()> {
        if !EXECUTABLE_DOMAINS.contains(&self.domain.as_str()) {
            return Err(Error::Message(format!(
                "Unsupported executable domain: {}",
                self.domain
            )));
        }
        if self.evaluator_seal_digest.is_empty() {
            return Err(Error::Message(
                "TypedExecutableCandidate requires an immutable evaluator_seal_digest".into(),
            ));
        }
        if self.candidate_id.is_empty() {
            let h = rfc8785_digest(&json!({
                "domain": self.domain,
                "generation": self.generation,
                "parent_ids": self.parent_ids,
                "parameters": self.parameters,
                "expression_ast": self.expression_ast,
                "evaluator_seal_digest": self.evaluator_seal_digest,
            }))?;
            let pref: String = self.domain.chars().take(8).collect();
            self.candidate_id = format!("exec-{}-g{:02}-{}", pref, self.generation, &h[..10]);
        }
        Ok(())
    }

    pub fn is_promotable(&self, max_allowed_error: f64) -> bool {
        self.sandbox_verified && self.correctness_passed && self.max_abs_error <= max_allowed_error
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EcosystemAllocation {
    pub system_id: String,
    pub population: String,
    pub priority_score: f64,
    pub allocated_trials: i64,
    pub allocated_gpu_seconds: f64,
}

impl EcosystemAllocation {
    pub fn digest(&self) -> Result<String> {
        Ok(rfc8785_digest(self)?)
    }
}

pub struct EcosystemCoordinator {
    pub total_gpu_budget_seconds: f64,
    pub total_trial_budget: i64,
}

impl Default for EcosystemCoordinator {
    fn default() -> Self {
        Self::new(7200.0, 64)
    }
}

impl EcosystemCoordinator {
    pub fn new(total_gpu_budget_seconds: f64, total_trial_budget: i64) -> Self {
        Self {
            total_gpu_budget_seconds: total_gpu_budget_seconds.max(60.0),
            total_trial_budget: total_trial_budget.max(1),
        }
    }

    pub fn allocate(
        &self,
        systems: &[(String, String, f64, f64, i64)],
    ) -> Vec<EcosystemAllocation> {
        if systems.is_empty() {
            return Vec::new();
        }
        let total_visits: i64 =
            systems.iter().map(|s| s.4.max(0)).sum::<i64>() + (systems.len() as i64);
        let mut scored: Vec<(String, String, f64)> = Vec::new();
        for (sys_id, pop, gap, ryield, visits) in systems {
            let closeness = if *gap > 0.0 {
                1.0 / (0.01 + gap.max(0.0))
            } else {
                0.25
            };
            let ucb =
                0.25 * ((total_visits.max(2) as f64).ln() / ((visits + 1).max(1) as f64)).sqrt();
            let prio = 0.45 * (closeness * 0.05).min(10.0)
                + 0.35 * (ryield.max(0.0) * 10.0).min(2.0)
                + ucb;
            scored.push((sys_id.clone(), pop.clone(), prio.max(1e-4)));
        }
        let tot_p: f64 = scored.iter().map(|x| x.2).sum();
        let mut allocs: Vec<EcosystemAllocation> = scored
            .into_iter()
            .map(|(sys_id, pop, prio)| {
                let frac = prio / tot_p;
                EcosystemAllocation {
                    system_id: sys_id,
                    population: pop,
                    priority_score: round_dec(prio, 6),
                    allocated_trials: ((frac * (self.total_trial_budget as f64)).round() as i64)
                        .max(1),
                    allocated_gpu_seconds: round_dec(frac * self.total_gpu_budget_seconds, 2),
                }
            })
            .collect();
        allocs.sort_by(|a, b| {
            b.priority_score
                .partial_cmp(&a.priority_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.system_id.cmp(&b.system_id))
        });
        allocs
    }
}

pub fn export_science_telemetry(
    ledger: &PopulationLedger,
    meta_engine: Option<&MetaEvolutionEngine>,
    strategy_summaries: &[ScientificFitnessSummary],
) -> Value {
    let mut pops_out = serde_json::Map::new();
    let mut lineage_edges = Vec::new();
    for &pop in POPULATIONS {
        let genomes: Vec<GenomeRecord> = ledger
            .populations
            .get(pop)
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default();
        let front = pareto_frontier(&genomes);
        let mut archive = MapElitesArchive::default();
        for g in &genomes {
            archive.insert(g.clone());
            for pid in &g.parent_ids {
                lineage_edges.push(json!({
                    "parent_id": pid,
                    "child_id": g.genome_id,
                    "operator": g.operator,
                    "population": pop,
                    "benchmark": g.benchmark,
                }));
            }
        }
        pops_out.insert(
            pop.to_string(),
            json!({
                "count": genomes.len(),
                "evaluated_count": genomes.iter().filter(|g| g.evaluated).count(),
                "pareto_frontier": front.into_iter().take(25).collect::<Vec<_>>(),
                "map_elites_coverage": round_dec(archive.coverage(), 6),
                "map_elites_qd_score": round_dec(archive.qd_score(), 6),
            }),
        );
    }
    json!({
        "schema_version": "hanzo.science.evolution_telemetry.v2",
        "populations": pops_out,
        "lineage_edges_count": lineage_edges.len(),
        "dead_ends_count": ledger.dead_ends.len(),
        "meta_strategies": meta_engine.map(|m| m.population.clone()).unwrap_or_default(),
        "operator_bandit_weights": meta_engine.map(|m| m.bandit.normalized_weights()).unwrap_or_default(),
        "scientific_fitness_summaries": strategy_summaries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lockbox_hygiene_and_scientific_fitness_and_meta_evolution() {
        let mut leaked = GenomeRecord::default();
        leaked.fitness.lockbox_score = Some(0.95);
        assert!(assert_no_lockbox_in_search(&leaked).is_err());

        let clean = GenomeRecord::default();
        assert!(assert_no_lockbox_in_search(&clean).is_ok());

        // Exact cross-language RFC 8785 SHA-256 parity with Python `hanzo_research.meta_evolution`
        assert_eq!(
            CostAccounting::default().digest().unwrap(),
            "5b664732232c29db95ff33aa27a10c4820ae886040bb0ca0af0bd57f97041b37"
        );
        assert_eq!(
            ScientificFitnessSummary::default().digest().unwrap(),
            "056cd94da728802c52ee2b63fbca17bc99bbbc49e2063b90834fce9284854c35"
        );
        assert_eq!(
            ImmutableEvaluatorSeal::default().digest().unwrap(),
            "1e069a36e570a7b5fd63286f089edda02e140cfd788585e3ee7531f9ff79c435"
        );
        assert_eq!(
            MetaStrategyGenome::default().digest().unwrap(),
            "7dbf950b6f1282857e4a8fcc18a631e7b1f0b934f5822c4e99fde57235528614"
        );
        assert_eq!(
            TypedExecutableCandidate::default().digest().unwrap(),
            "44861be3214651d8ca5ae6562a1cac8b05b3ea80b329761a29763539ecf34f54"
        );
        assert_eq!(
            EcosystemAllocation::default().digest().unwrap(),
            "07abe6349e19317b9187460e8d134102068e987acdd7d8f812b6b74d04055e83"
        );

        let gate = AdvancementGate {
            gate_id: "imdb_gate".into(),
            benchmark: "imdb".into(),
            jev_ref: 0.9652,
            min_margin_above_jev: 0.001,
            z_sampling: 0.5,
            shift_margin: 0.0,
            require_lockbox: false,
            require_unexposed_sealed: true,
        };
        let seal = ImmutableEvaluatorSeal::from_gate("seal-1", &gate, 24, 3600.0).unwrap();
        let mut meta_eng = MetaEvolutionEngine::new(seal.clone(), 20261129).unwrap();
        assert_eq!(meta_eng.population.len(), 6);

        // Tampering with gate must be rejected by ImmutableEvaluatorSeal
        let mut tampered_gate = gate.clone();
        tampered_gate.jev_ref = 0.90;
        assert!(meta_eng
            .score_meta_strategy(meta_eng.population[0].clone(), &[], &tampered_gate)
            .is_err());

        // Valid scientific fitness + meta-strategy evolution
        let mut g1 = GenomeRecord {
            genome_id: "g1".into(),
            population: "sentiment".into(),
            benchmark: "imdb".into(),
            evaluated: true,
            ..GenomeRecord::default()
        };
        g1.fitness.primary_score = 0.960;
        g1.fitness.cpu_seconds = 1.2;
        g1.fitness.wall_seconds = 1.2;

        let mut val_map = BTreeMap::new();
        val_map.insert("g1".into(), 0.9665);
        let oh = CostAccounting {
            teacher_gpu_seconds: 210.0,
            repr_cache_gpu_seconds: 881.41,
            cache_storage_bytes: 512_000_000,
            ..CostAccounting::default()
        };
        let sf = compute_scientific_fitness(
            "hanzo_hybrid",
            "sentiment",
            "imdb",
            &[g1],
            0.928,
            0.9652,
            Some(&val_map),
            Some(&[true, true, true]),
            Some(&oh),
            3600.0,
            0.001,
            Some(0.9665),
        );
        assert!(sf.best_qualified_fitness > 0.9652);
        assert!(sf.pareto_hypervolume > 0.0);
        assert!(sf.marginal_research_yield > sf.end_to_end_research_yield);
        assert!(sf.end_to_end_compute_to_threshold_hours.is_some());

        let scored = meta_eng
            .score_meta_strategy(meta_eng.population[5].clone(), &[sf], &gate)
            .unwrap();
        assert!(scored.meta_fitness > 0.5);
        meta_eng.population[5] = scored;

        let next_gen = meta_eng.evolve_next_generation(4).unwrap();
        assert_eq!(next_gen.len(), 4);
        assert!(next_gen.iter().all(|m| m.generation >= 1));

        // Evolution III: TypedExecutableCandidate + EcosystemCoordinator
        let mut exec = TypedExecutableCandidate {
            domain: "kai_inference_policy".into(),
            generation: 1,
            evaluator_seal_digest: seal.digest().unwrap(),
            sandbox_verified: true,
            correctness_passed: true,
            max_abs_error: 1e-5,
            primary_metric: 14.8,
            ..TypedExecutableCandidate::default()
        };
        exec.finalize().unwrap();
        assert!(exec.is_promotable(1e-2));

        let coord = EcosystemCoordinator::new(3600.0, 20);
        let allocs = coord.allocate(&[
            ("imdb".into(), "sentiment".into(), 0.005, 0.08, 4),
            ("arc".into(), "multiple_choice".into(), 0.12, 0.01, 2),
        ]);
        assert_eq!(allocs.len(), 2);
        assert_eq!(allocs[0].system_id, "imdb");
    }
}
