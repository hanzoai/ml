//! Routing-aware mixed-precision expert allocator for MoE models.
//!
//! Assigns per-(layer, expert) GGUF quantization tiers from observed router activation frequencies
//! subject to a hard resident weight byte budget (e.g. 11.5 GiB on 16 GB unified-memory APU / console
//! targets, or 8.5 / 6.0 GiB on 12 GB / 8 GB discrete GPUs). Cold tail experts remain in packed
//! `PQ2_0` (2.125 bpw) while frequently routed experts are upgraded to `Q4_K` / `Q6_K` in
//! descending order of routing-weighted fidelity gain per additional byte.

use super::GgmlDType;
use crate::Result;

/// One candidate quantization tier for an MoE expert slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertPrecisionTier {
    pub dtype: GgmlDType,
    /// Relative empirical quality score (higher is more faithful, e.g. PQ2_0=1.0, Q4K=1.85, Q6K=2.0).
    pub quality: f64,
}

impl ExpertPrecisionTier {
    pub const fn new(dtype: GgmlDType, quality: f64) -> Self {
        Self { dtype, quality }
    }

    /// Exact packed GGUF byte size for `elems` weights (must be divisible by `dtype.block_size()`).
    pub fn bytes_for(&self, elems: usize) -> Result<usize> {
        let blk = self.dtype.block_size();
        if !elems.is_multiple_of(blk) {
            crate::bail!(
                "routing_precision: expert elems {elems} not divisible by {:?} block size {blk}",
                self.dtype
            );
        }
        Ok((elems / blk) * self.dtype.type_size())
    }
}

/// Default progressive precision ladder: `PQ2_0` (2.125 bpw) -> `Q4K` (4.5 bpw) -> `Q6K` (6.56 bpw).
pub const DEFAULT_EXPERT_TIERS: [ExpertPrecisionTier; 3] = [
    ExpertPrecisionTier::new(GgmlDType::PQ2_0, 1.00),
    ExpertPrecisionTier::new(GgmlDType::Q4K, 1.85),
    ExpertPrecisionTier::new(GgmlDType::Q6K, 2.00),
];

/// Budget and geometry parameters for routing-aware mixed-precision planning.
#[derive(Clone, Debug)]
pub struct RoutingBudgetConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    /// Total scalar weights in one expert across its gate + up + down projections.
    pub expert_elems: usize,
    /// Resident bytes already claimed by dense layers, embeddings, norms, and KV cache reserve.
    pub base_resident_bytes: usize,
    /// Hard total resident byte budget (base + all routed experts must stay `<= budget_bytes`).
    pub budget_bytes: usize,
    /// Ordered low-to-high precision tiers.
    pub tiers: Vec<ExpertPrecisionTier>,
}

impl RoutingBudgetConfig {
    /// Zen Mini 35B-A3B preset targeting an 11.5 GiB resident weight budget on 16 GB unified memory
    /// (consumer APU / console / 16 GB laptops), with the 10.73 GiB PLE table demand-paged off GPU.
    pub fn zen_mini_16gb_unified(base_resident_bytes: usize) -> Self {
        Self {
            num_layers: 41,
            num_experts: 128,
            // 3 projections (gate, up, down) * 2048 * 768 = 4,718,592 weights per expert.
            expert_elems: 3 * 2048 * 768,
            base_resident_bytes,
            budget_bytes: (11.5 * 1024.0 * 1024.0 * 1024.0) as usize,
            tiers: DEFAULT_EXPERT_TIERS.to_vec(),
        }
    }

    /// 12 GB discrete GPU preset (8.5 GiB resident weight budget with host-memory assistance).
    pub fn zen_mini_12gb_discrete(base_resident_bytes: usize) -> Self {
        Self {
            budget_bytes: (8.5 * 1024.0 * 1024.0 * 1024.0) as usize,
            ..Self::zen_mini_16gb_unified(base_resident_bytes)
        }
    }
}

/// Output of [`plan_routing_precision`].
#[derive(Clone, Debug)]
pub struct RoutingPrecisionPlan {
    /// Selected dtype per `[layer][expert]`.
    pub dtypes: Vec<Vec<GgmlDType>>,
    /// Exact total resident bytes (`base_resident_bytes + expert_bytes`).
    pub total_bytes: usize,
    /// Exact resident bytes across all routed expert tensors.
    pub expert_bytes: usize,
    /// Number of `(layer, expert)` slots upgraded above the baseline tier.
    pub upgraded_experts: usize,
    /// Fraction of total routing traffic served by upgraded high-precision experts (`0.0..=1.0`).
    pub upgraded_traffic_share: f64,
}

/// Allocate per-(layer, expert) quantization tiers from routing counts under a hard byte budget.
///
/// Uses a greedy marginal-utility knapsack step (`routing_weight * delta_quality / delta_bytes`)
/// starting from the lowest-precision tier (`tiers[0]`, typically `PQ2_0`).
pub fn plan_routing_precision(
    cfg: &RoutingBudgetConfig,
    routing_counts: &[Vec<f64>],
) -> Result<RoutingPrecisionPlan> {
    if cfg.tiers.is_empty() {
        crate::bail!("routing_precision: at least one precision tier is required");
    }
    if routing_counts.len() != cfg.num_layers {
        crate::bail!(
            "routing_precision: expected {} layers of routing counts, got {}",
            cfg.num_layers,
            routing_counts.len()
        );
    }
    for (l, row) in routing_counts.iter().enumerate() {
        if row.len() != cfg.num_experts {
            crate::bail!(
                "routing_precision: layer {l} expected {} experts, got {}",
                cfg.num_experts,
                row.len()
            );
        }
    }

    let tier_bytes: Vec<usize> = cfg
        .tiers
        .iter()
        .map(|t| t.bytes_for(cfg.expert_elems))
        .collect::<Result<Vec<_>>>()?;

    let total_slots = cfg.num_layers * cfg.num_experts;
    let mut expert_bytes = total_slots * tier_bytes[0];
    let mut total_bytes = cfg.base_resident_bytes.saturating_add(expert_bytes);
    if total_bytes > cfg.budget_bytes {
        crate::bail!(
            "routing_precision: baseline {:?} footprint ({total_bytes} B) exceeds budget ({} B)",
            cfg.tiers[0].dtype,
            cfg.budget_bytes
        );
    }

    // Normalize routing probabilities per layer so every layer competes fairly for upgrades.
    let mut probs = vec![vec![0.0f64; cfg.num_experts]; cfg.num_layers];
    let mut total_prob = 0.0f64;
    for (l, row) in routing_counts.iter().enumerate() {
        let sum: f64 = row.iter().copied().filter(|v| v.is_finite() && *v > 0.0).sum();
        let norm = if sum > 0.0 { sum } else { cfg.num_experts as f64 };
        for (e, &cnt) in row.iter().enumerate() {
            let p = if sum > 0.0 {
                cnt.max(0.0) / norm
            } else {
                1.0 / norm
            };
            probs[l][e] = p;
            total_prob += p;
        }
    }

    let mut tier_idx = vec![vec![0usize; cfg.num_experts]; cfg.num_layers];

    // Candidate marginal upgrades: (score_per_byte, layer, expert, target_tier, delta_bytes).
    let mut upgrades: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
    for l in 0..cfg.num_layers {
        for e in 0..cfg.num_experts {
            let p = probs[l][e];
            for t in 1..cfg.tiers.len() {
                let dbytes = tier_bytes[t].saturating_sub(tier_bytes[t - 1]);
                let dqual = (cfg.tiers[t].quality - cfg.tiers[t - 1].quality).max(0.0);
                if dbytes == 0 || dqual <= 0.0 {
                    continue;
                }
                upgrades.push((p * dqual / (dbytes as f64), l, e, t, dbytes));
            }
        }
    }
    // Sort descending by utility per byte; deterministic tie-break on (layer, expert, tier).
    upgrades.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    // Apply upgrades progressively (a tier-2 upgrade only applies if the expert already reached tier-1,
    // which is guaranteed for concave quality-vs-bytes ladders and checked explicitly here).
    let mut changed = true;
    while changed {
        changed = false;
        for &(_, l, e, target_t, dbytes) in &upgrades {
            if tier_idx[l][e] + 1 == target_t && total_bytes + dbytes <= cfg.budget_bytes {
                tier_idx[l][e] = target_t;
                expert_bytes += dbytes;
                total_bytes += dbytes;
                changed = true;
            }
        }
    }

    let mut upgraded_experts = 0usize;
    let mut upgraded_prob = 0.0f64;
    let mut dtypes = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let mut row = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            let ti = tier_idx[l][e];
            if ti > 0 {
                upgraded_experts += 1;
                upgraded_prob += probs[l][e];
            }
            row.push(cfg.tiers[ti].dtype);
        }
        dtypes.push(row);
    }

    Ok(RoutingPrecisionPlan {
        dtypes,
        total_bytes,
        expert_bytes,
        upgraded_experts,
        upgraded_traffic_share: if total_prob > 0.0 {
            upgraded_prob / total_prob
        } else {
            0.0
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Tensor};
    use crate::quantized::QTensor;

    #[test]
    fn zen_mini_16gb_routing_plan_respects_budget_and_upgrades_hot_experts() -> Result<()> {
        // 3.5 GiB dense weights + quantized embeddings + KV reserve -> 8.0 GiB left for experts
        // inside an 11.5 GiB resident budget (all-PQ2_0 baseline is ~6.14 GiB).
        let base_bytes = (3.5 * 1024.0 * 1024.0 * 1024.0) as usize;
        let cfg = RoutingBudgetConfig::zen_mini_16gb_unified(base_bytes);
        // Zipfian routing distribution: top experts carry most traffic.
        let counts: Vec<Vec<f64>> = (0..cfg.num_layers)
            .map(|l| {
                (0..cfg.num_experts)
                    .map(|e| {
                        let rank = ((e + l * 7) % cfg.num_experts) + 1;
                        1000.0 / (rank as f64).powf(1.25)
                    })
                    .collect()
            })
            .collect();

        let plan = plan_routing_precision(&cfg, &counts)?;
        assert!(plan.total_bytes <= cfg.budget_bytes);
        assert!(plan.upgraded_experts > 0);
        // Upgraded hot experts must cover a strictly higher share of traffic than their slot share.
        let slot_share = plan.upgraded_experts as f64 / (cfg.num_layers * cfg.num_experts) as f64;
        assert!(
            plan.upgraded_traffic_share > slot_share * 1.5,
            "expected hot-expert traffic concentration: traffic={:.3} vs slots={:.3}",
            plan.upgraded_traffic_share,
            slot_share
        );
        // Verify rank-1 hottest expert on layer 0 (e=0) is upgraded while coldest tail (e=127) stays PQ2_0.
        assert_ne!(plan.dtypes[0][0], GgmlDType::PQ2_0);
        assert_eq!(plan.dtypes[0][127], GgmlDType::PQ2_0);
        Ok(())
    }

    #[test]
    fn pq2_0_imatrix_reduces_weighted_mse_on_hot_channels() -> Result<()> {
        let rows = 8usize;
        let cols = 128usize;
        let mut xs = vec![0.0f32; rows * cols];
        let mut imatrix = vec![1.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                // First 16 channels are high-importance (~0.90); remaining 112 low-importance
                // channels cluster around +-0.40, which pulls unweighted Lloyd-Max scale down
                // while imatrix-weighted Lloyd-Max stays locked onto the salient channels.
                xs[r * cols + c] = if c < 16 {
                    if (r + c) % 2 == 0 { 0.92 } else { -0.88 }
                } else if (r + c) % 2 == 0 {
                    0.42
                } else {
                    -0.38
                };
            }
        }
        for w in &mut imatrix[..16] {
            *w = 200.0;
        }
        let src = Tensor::from_vec(xs.clone(), (rows, cols), &Device::Cpu)?;
        let q_plain = QTensor::quantize(&src, GgmlDType::PQ2_0)?
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let q_im = QTensor::quantize_imatrix(&src, &imatrix, GgmlDType::PQ2_0)?
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let wmse = |recon: &[f32]| -> f64 {
            xs.iter()
                .zip(recon)
                .enumerate()
                .map(|(idx, (&a, &b))| {
                    let w = imatrix[idx % cols] as f64;
                    let d = (a - b) as f64;
                    w * d * d
                })
                .sum()
        };
        assert!(
            wmse(&q_im) < wmse(&q_plain),
            "PQ2_0 imatrix WMSE ({}) should beat unweighted WMSE ({})",
            wmse(&q_im),
            wmse(&q_plain)
        );
        Ok(())
    }
}
