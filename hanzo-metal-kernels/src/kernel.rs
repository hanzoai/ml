use crate::source::{
    AFFINE, BACKWARD, BINARY, CAST, CONV, FILL, GEMV, INDEXING, MLX_GEMM, MLX_SORT, OPTIM,
    PQ2_PREFILL, QUANTIZED, RANDOM, REDUCE, SDPA, SORT, TERNARY, UNARY,
};
use crate::utils::get_env_bool;
use crate::{
    ComputePipeline, ConstantValues, Device, Function, Library, MTLCompileOptions,
    MTLMathFloatingPointFunctions, MTLMathMode, MetalKernelError, Source,
};
use objc2::available;
use objc2::rc::Retained;
use std::collections::HashMap;
use std::sync::RwLock;

#[derive(Debug, Clone)]
pub enum KernelName {
    Ref(&'static str),
    Value(String),
}

impl AsRef<str> for KernelName {
    fn as_ref(&self) -> &str {
        match self {
            Self::Ref(r) => r,
            Self::Value(v) => v.as_str(),
        }
    }
}

impl std::hash::Hash for KernelName {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Self::Ref(r) => r.hash(state),
            Self::Value(v) => v.hash(state),
        }
    }
}

impl PartialEq for KernelName {
    fn eq(&self, other: &Self) -> bool {
        let v1: &str = self.as_ref();
        let v2: &str = other.as_ref();
        v1 == v2
    }
}

impl Eq for KernelName {}

impl From<&'static str> for KernelName {
    fn from(value: &'static str) -> Self {
        Self::Ref(value)
    }
}

impl From<String> for KernelName {
    fn from(value: String) -> Self {
        Self::Value(value)
    }
}

type Libraries = HashMap<Source, Library>;
type Pipelines = HashMap<(Source, KernelName, Option<ConstantValues>), ComputePipeline>;

#[derive(Debug)]
pub struct Kernels {
    libraries: RwLock<Libraries>,
    pipelines: RwLock<Pipelines>,
}

impl Default for Kernels {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernels {
    pub fn new() -> Self {
        let libraries = RwLock::new(Libraries::new());
        let pipelines = RwLock::new(Pipelines::new());
        Self {
            libraries,
            pipelines,
        }
    }

    fn get_library_source(&self, source: Source) -> &'static str {
        match source {
            Source::Affine => AFFINE,
            Source::Backward => BACKWARD,
            Source::Binary => BINARY,
            Source::Cast => CAST,
            Source::Conv => CONV,
            Source::Fill => FILL,
            Source::Gemm => MLX_GEMM,
            Source::Gemv => GEMV,
            Source::Indexing => INDEXING,
            Source::MlxSort => MLX_SORT,
            Source::Optim => OPTIM,
            Source::Pq2Prefill => PQ2_PREFILL,
            Source::Quantized => QUANTIZED,
            Source::Random => RANDOM,
            Source::Reduce => REDUCE,
            Source::Sort => SORT,
            Source::Ternary => TERNARY,
            Source::Unary => UNARY,
            Source::Sdpa => SDPA,
        }
    }

    /// Returns `true` when `hanzo-metal-kernels` embedded precompiled `.metallib` archives
    /// at build time (i.e. `METAL_PRECOMPILE` was not disabled and an Apple target was built).
    pub const fn has_precompiled_libraries() -> bool {
        Source::has_precompiled_libraries()
    }

    /// Load the given library from its [`Source`].
    ///
    /// Uses the build-time precompiled `.metallib` when embedded and `METAL_ENABLE_FAST_MATH`
    /// is enabled (default), falling back seamlessly to runtime MSL source compilation when
    /// built with `METAL_PRECOMPILE=0` or when `METAL_ENABLE_FAST_MATH=0` requests relaxed math.
    pub fn load_library(
        &self,
        device: &Device,
        source: Source,
    ) -> Result<Library, MetalKernelError> {
        if let Some(lib) = self.libraries.read()?.get(&source) {
            return Ok(lib.clone());
        }

        let mut libraries = self.libraries.write()?;
        // Recheck after acquiring the write lock in case another thread inserted it.
        if let Some(lib) = libraries.get(&source) {
            Ok(lib.clone())
        } else {
            let lib = {
                let fast_math_enabled = get_env_bool("METAL_ENABLE_FAST_MATH", true);
                let precompiled = source.precompiled_metallib();
                if fast_math_enabled && !precompiled.is_empty() {
                    device.new_library_with_data(precompiled)?
                } else {
                    let source_content = self.get_library_source(source);
                    let compile_options = get_compile_options();
                    device
                        .new_library_with_source(source_content, Some(&compile_options))
                        .map_err(|e| MetalKernelError::LoadLibraryError(e.to_string()))?
                }
            };
            libraries.insert(source, lib.clone());
            Ok(lib)
        }
    }

    fn load_function(
        &self,
        device: &Device,
        source: Source,
        name: &str,
        constants: Option<&ConstantValues>,
    ) -> Result<Function, MetalKernelError> {
        let func = self
            .load_library(device, source)?
            .get_function(name, constants)?;
        Ok(func)
    }

    /// Load the give pipeline
    /// loads the library from source, then gets the function [`name`] from
    /// that source
    pub fn load_pipeline_with_constants(
        &self,
        device: &Device,
        source: Source,
        name: impl Into<KernelName>,
        constants: Option<ConstantValues>,
    ) -> Result<ComputePipeline, MetalKernelError> {
        let key = (source, name.into(), constants);
        if let Some(pipeline) = self.pipelines.read()?.get(&key) {
            return Ok(pipeline.clone());
        }

        let mut pipelines = self.pipelines.write()?;
        // Recheck after acquiring the write lock in case another thread inserted it.
        if let Some(pipeline) = pipelines.get(&key) {
            Ok(pipeline.clone())
        } else {
            let (source, name, constants) = key;
            let func = self.load_function(device, source, name.as_ref(), constants.as_ref())?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))?;
            pipelines.insert((source, name, constants), pipeline.clone());

            Ok(pipeline)
        }
    }

    /// Load the give pipeline
    /// loads the library from source, then gets the function [`name`] from
    /// that source (without constants)
    pub fn load_pipeline(
        &self,
        device: &Device,
        source: Source,
        name: impl Into<KernelName>,
    ) -> Result<ComputePipeline, MetalKernelError> {
        self.load_pipeline_with_constants(device, source, name, None)
    }
}

fn get_compile_options() -> Retained<MTLCompileOptions> {
    let compile_options = MTLCompileOptions::new();
    //unsafe { compile_options.setEnableLogging(true) };

    let fast_math_enabled = get_env_bool("METAL_ENABLE_FAST_MATH", true);
    // Ref availability:
    // https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode
    if available!(macos = 15, ios = 18) {
        if fast_math_enabled {
            compile_options.setMathMode(MTLMathMode::Fast);
            compile_options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
        } else {
            compile_options.setMathMode(MTLMathMode::Relaxed);
            compile_options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        }
    } else {
        // For older OS versions we use the old api
        #[allow(deprecated)]
        compile_options.setFastMathEnabled(fast_math_enabled);
    }
    compile_options
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn concurrent_cache_loads_insert_once() {
        const THREADS: usize = 8;
        const WARM_HITS: usize = 100;

        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        let barrier = Barrier::new(THREADS);

        let pipelines = std::thread::scope(|scope| {
            let handles = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        let pipeline = kernels
                            .load_pipeline(&device, Source::Unary, "cos_f32")
                            .unwrap();
                        for _ in 0..WARM_HITS {
                            let cached = kernels
                                .load_pipeline(&device, Source::Unary, "cos_f32")
                                .unwrap();
                            assert!(std::ptr::eq(pipeline.as_ref(), cached.as_ref()));
                            kernels.load_library(&device, Source::Unary).unwrap();
                        }
                        pipeline
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect::<Vec<_>>()
        });

        assert!(pipelines
            .iter()
            .all(|pipeline| std::ptr::eq(pipelines[0].as_ref(), pipeline.as_ref())));
        assert_eq!(kernels.libraries.read().unwrap().len(), 1);
        assert_eq!(kernels.pipelines.read().unwrap().len(), 1);
    }

    #[test]
    fn load_all_19_sources_cold() {
        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        let has_precompiled = Kernels::has_precompiled_libraries();
        let start = std::time::Instant::now();
        let mut total_bytes = 0usize;

        for &source in Source::ALL {
            let bytes = source.precompiled_metallib().len();
            if has_precompiled {
                assert!(
                    bytes > 0,
                    "Expected non-empty precompiled metallib for {}",
                    source.name()
                );
            } else {
                assert_eq!(
                    bytes,
                    0,
                    "Expected empty stub for {} when METAL_PRECOMPILE=0",
                    source.name()
                );
            }
            total_bytes += bytes;
            let _lib = kernels.load_library(&device, source).unwrap();
        }

        let elapsed = start.elapsed();
        assert_eq!(kernels.libraries.read().unwrap().len(), Source::ALL.len());

        // Verify representative entry points including Steel PQ2_0/PTQ1_0 and function constants.
        for (source, fn_name) in [
            (Source::Backward, "layernorm_bwd_f32"),
            (Source::Fill, "fill_f32"),
            (Source::Optim, "adamw_f32"),
            (Source::Pq2Prefill, "pq2_0_prefill_mm_32x64x32_f32"),
            (Source::Pq2Prefill, "ptq1_0_prefill_mm_32x64x32_f32"),
            (Source::Random, "rand_uniform_f32"),
            (Source::Reduce, "softmax_f32"),
            (Source::Sort, "asort_asc_f32"),
            (Source::Unary, "cos_f32"),
        ] {
            kernels
                .load_pipeline(&device, source, fn_name)
                .unwrap_or_else(|e| panic!("Failed to load {fn_name} from {:?}: {e}", source));
        }

        // Verify function-constant specialization works identically on precompiled AIR.
        let ternary_constants = ConstantValues::new(vec![
            (0, crate::Value::Bool(true)),
            (1, crate::Value::Bool(true)),
            (2, crate::Value::Bool(true)),
        ]);
        kernels
            .load_pipeline_with_constants(
                &device,
                Source::Ternary,
                "where_u32_f32",
                Some(ternary_constants),
            )
            .expect("Function-constant specialization on Source::Ternary failed");

        eprintln!(
            "load_all_19_sources_cold: precompiled={has_precompiled} total_metallib_bytes={total_bytes} elapsed_ms={:.2}",
            elapsed.as_secs_f64() * 1000.0
        );
    }

    #[test]
    fn runtime_source_fallback_loads_library() {
        let device = Device::system_default().unwrap();
        let opts = get_compile_options();
        let lib = device
            .new_library_with_source(FILL, Some(&opts))
            .expect("Runtime MSL source fallback failed");
        lib.get_function("fill_f32", None)
            .expect("fill_f32 missing from runtime-compiled library");
    }
}
