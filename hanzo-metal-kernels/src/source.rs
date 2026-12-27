pub const AFFINE: &str = include_str!("metal_src/affine.metal");
pub const BACKWARD: &str = include_str!("metal_src/backward.metal");
pub const BINARY: &str = include_str!("metal_src/binary.metal");
pub const CAST: &str = include_str!("metal_src/cast.metal");
pub const CONV: &str = include_str!("metal_src/conv.metal");
pub const FILL: &str = include_str!("metal_src/fill.metal");
pub const INDEXING: &str = include_str!("metal_src/indexing.metal");
pub const GEMV: &str = include_str!("metal_src/gemv.metal");
pub const MLX_GEMM: &str = include_str!("metal_src/mlx_gemm.metal");
pub const OPTIM: &str = include_str!("metal_src/optim.metal");
pub const MLX_SORT: &str = include_str!("metal_src/mlx_sort.metal");
pub const PQ2_PREFILL: &str = include_str!("metal_src/pq2_prefill.metal");
pub const QUANTIZED: &str = include_str!("metal_src/quantized.metal");
pub const RANDOM: &str = include_str!("metal_src/random.metal");
pub const REDUCE: &str = include_str!("metal_src/reduce.metal");
pub const SORT: &str = include_str!("metal_src/sort.metal");
pub const TERNARY: &str = include_str!("metal_src/ternary.metal");
pub const UNARY: &str = include_str!("metal_src/unary.metal");
pub const SDPA: &str = include_str!("metal_src/scaled_dot_product_attention.metal");

pub const AFFINE_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/affine.metallib"));
pub const BACKWARD_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/backward.metallib"));
pub const BINARY_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/binary.metallib"));
pub const CAST_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/cast.metallib"));
pub const CONV_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/conv.metallib"));
pub const FILL_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/fill.metallib"));
pub const INDEXING_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/indexing.metallib"));
pub const GEMV_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/gemv.metallib"));
pub const MLX_GEMM_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/mlx_gemm.metallib"));
pub const OPTIM_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/optim.metallib"));
pub const MLX_SORT_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/mlx_sort.metallib"));
pub const PQ2_PREFILL_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/pq2_prefill.metallib"));
pub const QUANTIZED_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/quantized.metallib"));
pub const RANDOM_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/random.metallib"));
pub const REDUCE_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/reduce.metallib"));
pub const SORT_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/sort.metallib"));
pub const TERNARY_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/ternary.metallib"));
pub const UNARY_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/metallib/unary.metallib"));
pub const SDPA_METALLIB: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/metallib/scaled_dot_product_attention.metallib"
));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    Affine,
    Backward,
    Binary,
    Cast,
    Conv,
    Fill,
    Gemm,
    Gemv,
    Indexing,
    MlxSort,
    Optim,
    Pq2Prefill,
    Quantized,
    Random,
    Reduce,
    Sort,
    Ternary,
    Unary,
    Sdpa,
}

impl Source {
    pub const ALL: &'static [Source] = &[
        Source::Affine,
        Source::Backward,
        Source::Binary,
        Source::Cast,
        Source::Conv,
        Source::Fill,
        Source::Gemm,
        Source::Gemv,
        Source::Indexing,
        Source::MlxSort,
        Source::Optim,
        Source::Pq2Prefill,
        Source::Quantized,
        Source::Random,
        Source::Reduce,
        Source::Sort,
        Source::Ternary,
        Source::Unary,
        Source::Sdpa,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Source::Affine => "affine",
            Source::Backward => "backward",
            Source::Binary => "binary",
            Source::Cast => "cast",
            Source::Conv => "conv",
            Source::Fill => "fill",
            Source::Gemm => "mlx_gemm",
            Source::Gemv => "gemv",
            Source::Indexing => "indexing",
            Source::MlxSort => "mlx_sort",
            Source::Optim => "optim",
            Source::Pq2Prefill => "pq2_prefill",
            Source::Quantized => "quantized",
            Source::Random => "random",
            Source::Reduce => "reduce",
            Source::Sort => "sort",
            Source::Ternary => "ternary",
            Source::Unary => "unary",
            Source::Sdpa => "scaled_dot_product_attention",
        }
    }

    pub const fn precompiled_metallib(self) -> &'static [u8] {
        match self {
            Source::Affine => AFFINE_METALLIB,
            Source::Backward => BACKWARD_METALLIB,
            Source::Binary => BINARY_METALLIB,
            Source::Cast => CAST_METALLIB,
            Source::Conv => CONV_METALLIB,
            Source::Fill => FILL_METALLIB,
            Source::Gemm => MLX_GEMM_METALLIB,
            Source::Gemv => GEMV_METALLIB,
            Source::Indexing => INDEXING_METALLIB,
            Source::MlxSort => MLX_SORT_METALLIB,
            Source::Optim => OPTIM_METALLIB,
            Source::Pq2Prefill => PQ2_PREFILL_METALLIB,
            Source::Quantized => QUANTIZED_METALLIB,
            Source::Random => RANDOM_METALLIB,
            Source::Reduce => REDUCE_METALLIB,
            Source::Sort => SORT_METALLIB,
            Source::Ternary => TERNARY_METALLIB,
            Source::Unary => UNARY_METALLIB,
            Source::Sdpa => SDPA_METALLIB,
        }
    }

    #[allow(clippy::const_is_empty)]
    pub const fn has_precompiled_libraries() -> bool {
        !AFFINE_METALLIB.is_empty()
    }
}
