//! Hot-path [`ScheduleSpace`] definitions and physics-pruned comptime variant sets across all
//! model execution families: `PQ2_0` / `PTQ1_0` prefill (`BM={16,32,64}`) & decode (`M=1..4`),
//! `NVFP4` / `MXFP4` GEMM & MoE, `Trellis` decode / prefill / MoE, `FlashAttn`, `SDPA`, `GDN`,
//! and `DFlash2 QSA`.

use crate::discovery::{prune_tile_candidates, DeviceCapabilities, MeasuredPhysics, TileCandidate};
use crate::tune::evo::{Config, Space};

/// Canonical shape class folded into the XDG TSV autotune cache key `(hw_fp, op, shape_class)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ShapeClass {
    Decode {
        batch: usize,
        k: usize,
        n: usize,
    },
    Prefill {
        tokens: usize,
        k: usize,
        n: usize,
    },
    Attention {
        heads: usize,
        kv_heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
    },
    Recurrence {
        heads: usize,
        head_dim: usize,
        chunk: usize,
    },
    Moe {
        tokens: usize,
        experts: usize,
        top_k: usize,
        hidden: usize,
        inter: usize,
    },
    Norm {
        rows: usize,
        dim: usize,
    },
}

impl ShapeClass {
    /// Deterministic bucketed cache key string (never contains tabs or newlines).
    pub fn cache_key(&self) -> String {
        match *self {
            Self::Decode { batch, k, n } => format!("decode:m={batch},k={k},n={n}"),
            Self::Prefill { tokens, k, n } => {
                let tb = bucket_pow2(tokens);
                format!("prefill:t~{tb},k={k},n={n}")
            }
            Self::Attention {
                heads,
                kv_heads,
                seq_q,
                seq_k,
                head_dim,
            } => {
                let sq = bucket_pow2(seq_q);
                let sk = bucket_pow2(seq_k);
                format!("attn:nh={heads},nkv={kv_heads},sq~{sq},sk~{sk},d={head_dim}")
            }
            Self::Recurrence {
                heads,
                head_dim,
                chunk,
            } => format!("gdn:nh={heads},d={head_dim},c={chunk}"),
            Self::Moe {
                tokens,
                experts,
                top_k,
                hidden,
                inter,
            } => {
                let tb = bucket_pow2(tokens);
                format!("moe:t~{tb},e={experts},k={top_k},h={hidden},i={inter}")
            }
            Self::Norm { rows, dim } => format!("norm:rows={rows},dim={dim}"),
        }
    }
}

fn bucket_pow2(v: usize) -> usize {
    if v <= 1 {
        1
    } else {
        v.next_power_of_two()
    }
}

/// Every hot-path op family with a comptime schedule search space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScheduleFamily {
    Pq2Prefill,
    Pq2Decode,
    Ptq1Prefill,
    Ptq1Decode,
    Nvfp4Gemm,
    Nvfp4Moe,
    Mxfp4Gemm,
    Mxfp4Moe,
    TrellisDecode,
    TrellisPrefill,
    TrellisMoe,
    FlashAttn,
    Sdpa,
    Gdn,
    Dflash2Qsa,
}

impl ScheduleFamily {
    pub const ALL: [ScheduleFamily; 15] = [
        Self::Pq2Prefill,
        Self::Pq2Decode,
        Self::Ptq1Prefill,
        Self::Ptq1Decode,
        Self::Nvfp4Gemm,
        Self::Nvfp4Moe,
        Self::Mxfp4Gemm,
        Self::Mxfp4Moe,
        Self::TrellisDecode,
        Self::TrellisPrefill,
        Self::TrellisMoe,
        Self::FlashAttn,
        Self::Sdpa,
        Self::Gdn,
        Self::Dflash2Qsa,
    ];

    pub const fn op_name(self) -> &'static str {
        match self {
            Self::Pq2Prefill => "pq2_prefill",
            Self::Pq2Decode => "pq2_decode",
            Self::Ptq1Prefill => "ptq1_prefill",
            Self::Ptq1Decode => "ptq1_decode",
            Self::Nvfp4Gemm => "nvfp4_gemm",
            Self::Nvfp4Moe => "nvfp4_moe",
            Self::Mxfp4Gemm => "mxfp4_gemm",
            Self::Mxfp4Moe => "mxfp4_moe",
            Self::TrellisDecode => "trellis_decode",
            Self::TrellisPrefill => "trellis_prefill",
            Self::TrellisMoe => "trellis_moe",
            Self::FlashAttn => "flash_attn",
            Self::Sdpa => "sdpa",
            Self::Gdn => "gdn_recurrence",
            Self::Dflash2Qsa => "dflash2_qsa",
        }
    }
}

/// One physics-pruned comptime candidate schedule ready for `Tuner` dispatch or `Evolution` seeding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleCandidate {
    pub name: String,
    pub config: Config,
    pub tile: TileCandidate,
}

/// Complete comptime schedule space for one hot-path [`ScheduleFamily`], bridged directly into
/// [`prune_tile_candidates`] for physics-driven pruning.
pub struct ScheduleSpace {
    pub family: ScheduleFamily,
    pub op_name: &'static str,
    pub space: Space,
}

impl ScheduleSpace {
    /// Construct the comptime schedule space for `family`.
    pub fn for_family(family: ScheduleFamily) -> Self {
        let space = match family {
            ScheduleFamily::Pq2Prefill | ScheduleFamily::Ptq1Prefill => Space::new()
                .param("BM", [16, 32, 64])
                .param("BN", [32, 64])
                .param("BK", [32, 64])
                .param("WARPS", [2, 4])
                .param("TC", [0, 1]),
            ScheduleFamily::Pq2Decode | ScheduleFamily::Ptq1Decode => Space::new()
                .param("M", [1, 2, 3, 4])
                .param("BN", [16, 32, 64])
                .param("WARPS", [2, 4, 8])
                .param("UNROLL", [1, 2]),
            ScheduleFamily::Nvfp4Gemm | ScheduleFamily::Mxfp4Gemm => Space::new()
                .param("BM", [32, 64, 128])
                .param("BN", [64, 128])
                .param("BK", [64, 128])
                .param("WARPS", [4, 8])
                .param("TC", [0, 1])
                .constraint(|c, s| c.get(s, "BM") * c.get(s, "BN") <= 128 * 128),
            ScheduleFamily::Nvfp4Moe | ScheduleFamily::Mxfp4Moe => Space::new()
                .param("BM", [16, 32, 64])
                .param("BN", [32, 64, 128])
                .param("BK", [32, 64])
                .param("WARPS", [2, 4, 8])
                .param("TC", [0, 1]),
            ScheduleFamily::TrellisDecode => Space::new()
                .param("M", [1, 2, 3, 4])
                .param("BN", [16, 32, 64])
                .param("TILE_K", [32, 64])
                .param("WARPS", [2, 4, 8]),
            ScheduleFamily::TrellisPrefill | ScheduleFamily::TrellisMoe => Space::new()
                .param("BM", [16, 32, 64])
                .param("BN", [32, 64])
                .param("TILE_K", [32, 64])
                .param("WARPS", [2, 4, 8])
                .param("TC", [0, 1]),
            ScheduleFamily::FlashAttn => Space::new()
                .param("BR", [16, 32, 64])
                .param("BC", [16, 32, 64])
                .param("WARPS", [2, 4])
                .param("TC", [0, 1])
                .constraint(|c, s| c.get(s, "BR") <= c.get(s, "BC") * 2),
            ScheduleFamily::Sdpa => Space::new()
                .param("BR", [16, 32])
                .param("BC", [32, 64])
                .param("WARPS", [2, 4])
                .param("TC", [0, 1]),
            ScheduleFamily::Gdn => Space::new()
                .param("CHUNK", [16, 32, 64])
                .param("HD_TILE", [32, 64])
                .param("WARPS", [2, 4]),
            ScheduleFamily::Dflash2Qsa => Space::new()
                .param("BR", [16, 32])
                .param("BC", [32, 64])
                .param("DRAFT_BLK", [4, 8, 16])
                .param("WARPS", [2, 4])
                .param("TC", [0, 1]),
        };

        Self {
            family,
            op_name: family.op_name(),
            space,
        }
    }

    /// Convert a [`Config`] in this space to its physical [`TileCandidate`] resource estimate.
    pub fn to_tile_candidate(&self, cfg: &Config) -> TileCandidate {
        let name = cfg.name(&self.space);
        let s = &self.space;
        match self.family {
            ScheduleFamily::Pq2Prefill | ScheduleFamily::Ptq1Prefill => {
                let bm = cfg.get(s, "BM") as u32;
                let bn = cfg.get(s, "BN") as u32;
                let bk = cfg.get(s, "BK") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let tc = cfg.get(s, "TC") != 0;
                // A tile (FP16) + dequantized B scratch (FP16)
                let lds = ((bm * bk + bn * bk) as usize) * 2;
                TileCandidate {
                    name,
                    bm,
                    bn,
                    bk,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: if bm >= 64 { 128 } else { 80 },
                    requires_tensor_core: tc,
                }
            }
            ScheduleFamily::Pq2Decode | ScheduleFamily::Ptq1Decode => {
                let m = cfg.get(s, "M") as u32;
                let bn = cfg.get(s, "BN") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let unroll = cfg.get(s, "UNROLL") as u32;
                let lds = ((m * 128 + bn * 16) as usize) * 2;
                TileCandidate {
                    name,
                    bm: m,
                    bn,
                    bk: 32 * unroll,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: 48 + 16 * unroll,
                    requires_tensor_core: false,
                }
            }
            ScheduleFamily::Nvfp4Gemm
            | ScheduleFamily::Mxfp4Gemm
            | ScheduleFamily::Nvfp4Moe
            | ScheduleFamily::Mxfp4Moe => {
                let bm = cfg.get(s, "BM") as u32;
                let bn = cfg.get(s, "BN") as u32;
                let bk = cfg.get(s, "BK") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let tc = cfg.get(s, "TC") != 0;
                // FP4 weights (0.5 B/elem) + FP16 activations (2 B/elem) + block scales
                let lds = (bm * bk) as usize * 2 + ((bn * bk) as usize / 2) + 2048;
                TileCandidate {
                    name,
                    bm,
                    bn,
                    bk,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: if bm >= 128 || bn >= 128 { 160 } else { 96 },
                    requires_tensor_core: tc,
                }
            }
            ScheduleFamily::TrellisDecode => {
                let m = cfg.get(s, "M") as u32;
                let bn = cfg.get(s, "BN") as u32;
                let bk = cfg.get(s, "TILE_K") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let lds = ((m * bk + bn * 16) as usize) * 2 + 1024;
                TileCandidate {
                    name,
                    bm: m,
                    bn,
                    bk,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: 72,
                    requires_tensor_core: false,
                }
            }
            ScheduleFamily::TrellisPrefill | ScheduleFamily::TrellisMoe => {
                let bm = cfg.get(s, "BM") as u32;
                let bn = cfg.get(s, "BN") as u32;
                let bk = cfg.get(s, "TILE_K") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let tc = cfg.get(s, "TC") != 0;
                let lds = ((bm * bk + bn * bk) as usize) * 2 + 2048;
                TileCandidate {
                    name,
                    bm,
                    bn,
                    bk,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: if bm >= 64 { 128 } else { 88 },
                    requires_tensor_core: tc,
                }
            }
            ScheduleFamily::FlashAttn | ScheduleFamily::Sdpa => {
                let br = cfg.get(s, "BR") as u32;
                let bc = cfg.get(s, "BC") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let tc = cfg.get(s, "TC") != 0;
                // Q tile + K/V tiles at head_dim=64 in FP16
                let lds = ((br * 64 + bc * 64 * 2) as usize) * 2;
                TileCandidate {
                    name,
                    bm: br,
                    bn: bc,
                    bk: 64,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: if br >= 64 || bc >= 64 { 128 } else { 80 },
                    requires_tensor_core: tc,
                }
            }
            ScheduleFamily::Gdn => {
                let chunk = cfg.get(s, "CHUNK") as u32;
                let hd = cfg.get(s, "HD_TILE") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let lds = ((chunk * hd) as usize) * 4;
                TileCandidate {
                    name,
                    bm: chunk,
                    bn: hd,
                    bk: 32,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: 96,
                    requires_tensor_core: false,
                }
            }
            ScheduleFamily::Dflash2Qsa => {
                let br = cfg.get(s, "BR") as u32;
                let bc = cfg.get(s, "BC") as u32;
                let draft = cfg.get(s, "DRAFT_BLK") as u32;
                let warps = cfg.get(s, "WARPS") as u32;
                let tc = cfg.get(s, "TC") != 0;
                let lds = ((br * 64 + bc * 64 + draft * 64) as usize) * 2;
                TileCandidate {
                    name,
                    bm: br,
                    bn: bc,
                    bk: draft * 8,
                    warps,
                    shared_mem_bytes: lds,
                    registers_per_thread: 96,
                    requires_tensor_core: tc,
                }
            }
        }
    }

    /// Return all physics-pruned, roofline-ranked comptime schedules for `(caps, physics)`.
    pub fn pruned_candidates(
        &self,
        caps: &DeviceCapabilities,
        physics: &MeasuredPhysics,
    ) -> Vec<ScheduleCandidate> {
        let configs = self.space.enumerate();
        let tiles: Vec<TileCandidate> = configs.iter().map(|c| self.to_tile_candidate(c)).collect();
        let survivors = prune_tile_candidates(caps, physics, &tiles);
        survivors
            .into_iter()
            .filter_map(|tile| {
                let config = self.space.parse(&tile.name)?;
                Some(ScheduleCandidate {
                    name: tile.name.clone(),
                    config,
                    tile,
                })
            })
            .collect()
    }
}
