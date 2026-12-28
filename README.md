<p align="center"><img src=".github/hero.svg" alt="ml" width="880"></p>

# Hanzo ML

[![Open in Hanzo](https://hanzo.app/badges/open-in-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/ml&ref=main&action=open) [![Edit with Hanzo](https://hanzo.app/badges/edit-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/ml&ref=main&action=edit) [![Deploy with Hanzo](https://hanzo.app/badges/deploy-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/ml&ref=main&action=deploy)

[![crates.io](https://img.shields.io/crates/v/hanzo-ml.svg?style=flat-square&color=black)](https://crates.io/crates/hanzo-ml)
[![docs.rs](https://img.shields.io/docsrs/hanzo-ml?style=flat-square&color=black)](https://docs.rs/hanzo-ml)
[![license](https://img.shields.io/badge/license-MIT%2FApache--2.0-black?style=flat-square)](https://github.com/hanzoai/ml)

**Fast, multi-backend tensor & ML for Rust — CPU · CUDA · Metal · ROCm · Vulkan, with quantization built in.**

Hanzo ML is a lightweight, memory-safe machine-learning framework for Rust, tuned for performance and
built for real deployment — the compute core beneath [Hanzo](https://hanzo.ai) inference. Built for the
Hanzo stack with optimizations for Edge AI, quantization, multimodal workloads, and NVIDIA GB10 / DGX
Spark unified memory. It is the canonical Rust implementation of the Hanzo compute substrate: one core,
every backend, from a browser tab to a datacenter GPU.

## Key Features

- **Six Backends, One API**: GPU acceleration via CUDA (incl. unified/managed memory for NVIDIA GB10 / DGX Spark and Blackwell `sm_121`, plus vectorized BF16/F32 kernels), Metal (Apple Silicon), ROCm (AMD RDNA3.5 `gfx1151` & `gfx1201`), Vulkan (incl. AMD Wave64), WebAssembly, and CPU (AVX2/AVX-512/AMX/NEON repacked kernels, Intel MKL, Apple Accelerate, T-MAC ternary CPU LUT).
- **Portable GPU Kernel DSL (`hanzo-kernel`)**: Write a kernel once in Rust and lower it to CUDA, ROCm, Vulkan, Metal, and CPU — including canonical 2-pass Split-KV FlashAttention decode, phase/shape/backend-aware kernel selection policy, and fused Hadamard FWHT.
- **Full Quantization Zoo**: GGUF/GGML (22+ formats: Q4/Q5/Q8, K-quants Q2_K–Q6_K, IQ1–IQ4, ternary TQ1_0/TQ2_0, plus Bonsai-2 1-bit/ternary `PQ2_0`/`PTQ1_0`/`Q1_0`/`Q2_0` and `BITCOS` sparse ternary IR), AFQ, GPTQ, AWQ, MXFP4. On AMD `gfx1151` the full GGUF quant zoo decodes resident + bit-exact through one unified compute core.
- **Multimodal & Scientific Computing**: Text, vision, audio, 3D (`hanzo-3d`), ONNX evaluation (`hanzo-onnx`), finite-state active inference (`hanzo-active-inference`), and distributed/multi-stage training (`hanzo-train`, `hanzo-seneca`).
- **Canonical `ML_*` Configuration**: Unified environment-variable switches across all backends and runtime policies.
- **Rust Native & Hanzo Engine Ready**: Memory-safe, zero-cost abstractions powering [Hanzo Engine](https://github.com/hanzoai/engine).

## Get started

Make sure that you have [`hanzo-ml`](https://github.com/hanzoai/ml/tree/main/hanzo-ml) correctly installed as described in the [installation guide](https://github.com/hanzoai/ml/blob/main/hanzo-ml-book/src/guide/installation.md).

Let's see how to run a simple matrix multiplication.
Write the following to your `myapp/src/main.rs` file:
```rust
use hanzo_ml::{Device, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::Cpu;

    let a = Tensor::randn(0f32, 1., (2, 3), &device)?;
    let b = Tensor::randn(0f32, 1., (3, 4), &device)?;

    let c = a.matmul(&b)?;
    println!("{c}");
    Ok(())
}
```

`cargo run` should display a tensor of shape `Tensor[[2, 4], f32]`.


Having installed `hanzo` with Cuda support, simply define the `device` to be on GPU:

```diff
- let device = Device::Cpu;
+ let device = Device::new_cuda(0)?;
```

For more advanced examples, please have a look at the following section.

## Check out our examples

Browser (WASM) examples — build and run locally from [`hanzo-ml-wasm-examples`](https://github.com/hanzoai/ml/tree/main/hanzo-ml-wasm-examples):
- **yolo**: pose estimation and object recognition.
- **whisper**: speech recognition.
- **llama2.c**: text generation.
- **T5**: text generation.
- **Phi-1.5 / Phi-2**: text generation.
- **Segment Anything Model**: image segmentation.
- **BLIP**: image captioning.

We also provide some command line based examples using state of the art models:

- [LLaMA v1, v2, and v3](./hanzo-ml-examples/examples/llama/): general LLM, includes
  the SOLAR-10.7B variant.
- [Falcon](./hanzo-ml-examples/examples/falcon/): general LLM.
- [Codegeex4](./hanzo-ml-examples/examples/codegeex4-9b/): Code completion, code interpreter, web search, function calling, repository-level
- [GLM4](./hanzo-ml-examples/examples/glm4/): Open Multilingual Multimodal Chat LMs by THUDM
- [Gemma v1 and v2](./hanzo-ml-examples/examples/gemma/): 2b and 7b+/9b general LLMs from Google Deepmind.
- [RecurrentGemma](./hanzo-ml-examples/examples/recurrent-gemma/): 2b and 7b
  Griffin based models from Google that mix attention with a RNN like state.
- [Phi-1, Phi-1.5, Phi-2, and Phi-3](./hanzo-ml-examples/examples/phi/): 1.3b,
  2.7b, and 3.8b general LLMs with performance on par with 7b models.
- [StableLM-3B-4E1T](./hanzo-ml-examples/examples/stable-lm/): a 3b general LLM
  pre-trained on 1T tokens of English and code datasets. Also supports
  StableLM-2, a 1.6b LLM trained on 2T tokens, as well as the code variants.
- [Mamba](./hanzo-ml-examples/examples/mamba/): an inference only
  implementation of the Mamba state space model.
- [Mistral7b-v0.1](./hanzo-ml-examples/examples/mistral/): a 7b general LLM with
  better performance than all publicly available 13b models as of 2023-09-28.
- [Mixtral8x7b-v0.1](./hanzo-ml-examples/examples/mixtral/): a sparse mixture of
  experts 8x7b general LLM with better performance than a Llama 2 70B model with
  much faster inference.
- [StarCoder](./hanzo-ml-examples/examples/bigcode/) and
  [StarCoder2](./hanzo-ml-examples/examples/starcoder2/): LLM specialized to code generation.
- [Qwen1.5](./hanzo-ml-examples/examples/qwen/): Bilingual (English/Chinese) LLMs.
- [RWKV v5 and v6](./hanzo-ml-examples/examples/rwkv/): An RNN with transformer level LLM
  performance.
- [Replit-code-v1.5](./hanzo-ml-examples/examples/replit-code/): a 3.3b LLM specialized for code completion.
- [Yi-6B / Yi-34B](./hanzo-ml-examples/examples/yi/): two bilingual
  (English/Chinese) general LLMs with 6b and 34b parameters.
- [Quantized LLaMA](./hanzo-ml-examples/examples/quantized/): quantized version of
  the LLaMA model using the same quantization techniques as
  [llama.cpp](https://github.com/ggerganov/llama.cpp).

<img src="https://github.com/hanzoai/ml/raw/main/hanzo-ml-examples/examples/quantized/assets/aoc.gif" width="600">
  
- [Stable Diffusion](./hanzo-ml-examples/examples/stable-diffusion/): text to
  image generative model, support for the 1.5, 2.1, SDXL 1.0 and Turbo versions.

<img src="https://github.com/hanzoai/ml/raw/main/hanzo-ml-examples/examples/stable-diffusion/assets/stable-diffusion-xl.jpg" width="200">

- [Wuerstchen](./hanzo-ml-examples/examples/wuerstchen/): another text to
  image generative model.

<img src="https://github.com/hanzoai/ml/raw/main/hanzo-ml-examples/examples/wuerstchen/assets/cat.jpg" width="200">

- [yolo-v3](./hanzo-ml-examples/examples/yolo-v3/) and
  [yolo-v8](./hanzo-ml-examples/examples/yolo-v8/): object detection and pose
  estimation models.

<img src="https://github.com/hanzoai/ml/raw/main/hanzo-ml-examples/examples/yolo-v8/assets/bike.od.jpg" width="200"><img src="https://github.com/hanzoai/ml/raw/main/hanzo-ml-examples/examples/yolo-v8/assets/bike.pose.jpg" width="200">
- [segment-anything](./hanzo-ml-examples/examples/segment-anything/): image
  segmentation model with prompt.

<img src="https://github.com/hanzoai/ml/raw/main/hanzo-ml-examples/examples/segment-anything/assets/sam_merged.jpg" width="200">

- [SegFormer](./hanzo-ml-examples/examples/segformer/): transformer based semantic segmentation model.
- [Whisper](./hanzo-ml-examples/examples/whisper/): speech recognition model.
- [EnCodec](./hanzo-ml-examples/examples/encodec/): high-quality audio compression
  model using residual vector quantization.
- [MetaVoice](./hanzo-ml-examples/examples/metavoice/): foundational model for
  text-to-speech.
- [Parler-TTS](./hanzo-ml-examples/examples/parler-tts/): large text-to-speech
  model.
- [T5](./hanzo-ml-examples/examples/t5), [Bert](./hanzo-ml-examples/examples/bert/),
  [JinaBert](./hanzo-ml-examples/examples/jina-bert/) : useful for sentence embeddings.
- [DINOv2](./hanzo-ml-examples/examples/dinov2/): computer vision model trained
  using self-supervision (can be used for imagenet classification, depth
  evaluation, segmentation).
- [VGG](./hanzo-ml-examples/examples/vgg/),
  [RepVGG](./hanzo-ml-examples/examples/repvgg): computer vision models.
- [BLIP](./hanzo-ml-examples/examples/blip/): image to text model, can be used to
  generate captions for an image.
- [CLIP](./hanzo-ml-examples/examples/clip/): multi-model vision and language
  model.
- [TrOCR](./hanzo-ml-examples/examples/trocr/): a transformer OCR model, with
  dedicated submodels for hand-writing and printed recognition.
- [Marian-MT](./hanzo-ml-examples/examples/marian-mt/): neural machine translation
  model, generates the translated text from the input text.
- [Moondream](./hanzo-ml-examples/examples/moondream/): tiny computer-vision model 
  that can answer real-world questions about images.

Run them using commands like:
```
cargo run --example quantized --release
```

In order to use **CUDA** add `--features cuda` to the example command line. If
you have cuDNN installed, use `--features cudnn` for even more speedups.

There are also some wasm examples for whisper and
[llama2.c](https://github.com/karpathy/llama2.c). Build and run them locally with
`trunk` from [`hanzo-ml-wasm-examples`](https://github.com/hanzoai/ml/tree/main/hanzo-ml-wasm-examples)
(whisper, llama2.c, T5, Phi-1.5 / Phi-2, Segment Anything Model).

For LLaMA2, run the following command to retrieve the weight files and start a
test server:
```bash
cd hanzo-ml-wasm-examples/llama2-c
# Tiny Llama-2 weights from Andrej Karpathy's tinyllamas (see the example README for tokenizer.json):
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin -O model.bin
trunk serve --release --port 8081
```
And then head over to
[http://localhost:8081/](http://localhost:8081/).

<!--- ANCHOR: useful_libraries --->

<!--- ANCHOR: features --->

## Features

- Simple syntax, looks and feels like PyTorch.
    - Model training.
    - Embed user-defined ops/kernels, such as [flash-attention v2](https://github.com/hanzoai/ml/blob/89ba005962495f2bfbda286e185e9c3c7f5300a3/hanzo-flash-attn/src/lib.rs#L152).
- Backends & Hardware Targets.
    - **CPU**: Optimized SIMD kernels (AVX-512/AVX2/MKL on x86_64, NEON dotprod/i8mm + Accelerate on ARM64/Apple Silicon).
    - **CUDA**: Blackwell/Hopper/Ampere/Ada including FP4/NVFP4 Tensor Core MMA, FlashAttention, unified memory on DGX Spark GB10, and multi-GPU via NCCL.
    - **ROCm**: Instinct CDNA2/3/4 and RDNA 3/3.5/4 native WMMA, dp4a, and grouped MoE prefill/decode kernels.
    - **Metal**: Apple Silicon unified-memory native quantized matvec, tiled prefill, grouped MoE, and GDN kernels.
    - **Vulkan**: Portable compute backend across discrete GPUs, desktop/mobile APUs (RDNA 3.5, Intel Xe2/Xe3), and 16 GB RDNA 2 console APUs (`GFX1013`):
        - Native zero-padding 17-word (`68 B`) paired `PQ2_0` ternary decode, MoE matvec, and small-batch GEMM with 256-entry LDS lookup tables (`q2tab`) and 16-lane cooperative K-reduction.
        - Persistent CSR-grouped `moe_grouped_pq2_0` and `mmq_q4k_id` Vulkan DSL kernels (`hanzo-kernel`, Wave32 & Wave64) sharing GPU CSR bins across gate and up projections.
        - Quantized on-GPU row gather (`gather_qrows`) avoiding full-table FP32 dequantization.
        - Automatic dedicated compute-queue (ACE) selection, persistent on-disk `VkPipelineCache` validated by `(vendorID, deviceID, pipelineCacheUUID)`, userspace fence spin, and hardware-guarded `int_dot8` / cooperative-matrix probing (`GFX1013` safe).
    - **WASM**: Browser execution support.
- Low-Memory MoE Streaming (`hanzo_ml::quantized::expert_stream`).
    - Streams stacked `[E, N, K]` GGUF routed-expert banks directly from NVMe under a bounded LRU cache (`set_budget_bytes`, `set_no_page_cache`) across Linux (`pread` + `POSIX_FADV_DONTNEED`), macOS/iOS (`pread` + `F_NOCACHE`), and Windows (`seek_read`).
    - Lock-free concurrent batch reads (`fetch_batch`) with batch-slot eviction protection, post-prefill union demotion (`demote`), learned hot-expert pinning, and `StreamStats` telemetry.
- Included models.
    - Language Models.
        - LLaMA v1, v2, and v3 with variants such as SOLAR-10.7B.
        - Falcon.
        - StarCoder, StarCoder2.
        - Phi 1, 1.5, 2, and 3.
        - Mamba, Minimal Mamba
        - Gemma v1 2b and 7b+, v2 2b and 9b.
        - Mistral 7b v0.1.
        - Mixtral 8x7b v0.1.
        - StableLM-3B-4E1T, StableLM-2-1.6B, Stable-Code-3B.
        - Replit-code-v1.5-3B.
        - Bert.
        - Yi-6B and Yi-34B.
        - Qwen1.5, Qwen1.5 MoE.
        - RWKV v5 and v6.
    - Quantized LLMs.
        - Llama 7b, 13b, 70b, as well as the chat and code variants.
        - Mistral 7b, and 7b instruct.
        - Mixtral 8x7b.
        - Zephyr 7b a and b (Mistral-7b based).
        - OpenChat 3.5 (Mistral-7b based).
    - Text to text.
        - T5 and its variants: FlanT5, UL2, MADLAD400 (translation), CoEdit (Grammar correction).
        - Marian MT (Machine Translation).
    - Text to image.
        - Stable Diffusion v1.5, v2.1, XL v1.0.
        - Wurstchen v2.
    - Image to text.
        - BLIP.
        - TrOCR.
    - Audio.
        - Whisper, multi-lingual speech-to-text.
        - EnCodec, audio compression model.
        - MetaVoice-1B, text-to-speech model.
        - Parler-TTS, text-to-speech model.
    - Computer Vision Models.
        - DINOv2, ConvMixer, EfficientNet, ResNet, ViT, VGG, RepVGG, ConvNeXT,
          ConvNeXTv2, MobileOne, EfficientVit (MSRA), MobileNetv4, Hiera, FastViT.
        - yolo-v3, yolo-v8.
        - Segment-Anything Model (SAM).
        - SegFormer.
- File formats: load models from safetensors, npz, ggml, or PyTorch files.
- Serverless (on CPU), small and fast deployments.
- Quantization support across GGUF `Q2_K`–`Q8_0`, `IQ1`–`IQ4`, `TQ2_0`, native `PQ2_0` / `PTQ1_0` ternary (with importance-matrix Lloyd-Max quantization and routing-aware mixed-precision budget planning), `MXFP4`, `NVFP4`, and `AFQ`.

<!--- ANCHOR_END: features --->

## How to use

<!--- ANCHOR: cheatsheet --->
Cheatsheet:

|            | Using PyTorch                            | Using Hanzo ML                                                   |
|------------|------------------------------------------|------------------------------------------------------------------|
| Creation   | `torch.Tensor([[1, 2], [3, 4]])`         | `Tensor::new(&[[1f32, 2.], [3., 4.]], &Device::Cpu)?`           |
| Creation   | `torch.zeros((2, 2))`                    | `Tensor::zeros((2, 2), DType::F32, &Device::Cpu)?`               |
| Indexing   | `tensor[:, :4]`                          | `tensor.i((.., ..4))?`                                           |
| Operations | `tensor.view((2, 2))`                    | `tensor.reshape((2, 2))?`                                        |
| Operations | `a.matmul(b)`                            | `a.matmul(&b)?`                                                  |
| Arithmetic | `a + b`                                  | `&a + &b`                                                        |
| Device     | `tensor.to(device="cuda")`               | `tensor.to_device(&Device::new_cuda(0)?)?`                            |
| Dtype      | `tensor.to(dtype=torch.float16)`         | `tensor.to_dtype(&DType::F16)?`                                  |
| Saving     | `torch.save({"A": A}, "model.bin")`      | `hanzo_ml::safetensors::save(&HashMap::from([("A", A)]), "model.safetensors")?` |
| Loading    | `weights = torch.load("model.bin")`      | `hanzo_ml::safetensors::load("model.safetensors", &device)`        |

<!--- ANCHOR_END: cheatsheet --->


## Structure

- [hanzo-ml](./hanzo-ml): core ops, devices, quantization, and the `Tensor` type
- [hanzo-nn](./hanzo-nn/): neural network layers, norms, and opt-in T-MAC ternary CPU LUT inference
- [hanzo-transformers](./hanzo-transformers): transformer and multimodal model building blocks
- [hanzo-kernel](./hanzo-kernel/) + [hanzo-kernel-macros](./hanzo-kernel-macros/): the portable GPU kernel DSL, one Rust source lowered to CUDA, ROCm, Vulkan, Metal, and CPU
- [hanzo-kernels](./hanzo-kernels/): hand-tuned CUDA quantization, MoE, and vectorized elementwise/reduction kernels
- [hanzo-rocm-kernels](./hanzo-rocm-kernels/): AMD ROCm / HIP quantized and FlashAttention kernels
- [hanzo-metal-kernels](./hanzo-metal-kernels/): Apple Silicon Metal kernels
- [hanzo-flash-attn](./hanzo-flash-attn): FlashAttention-2, with v3 in [hanzo-flash-attn-v3](./hanzo-flash-attn-v3)
- [hanzo-3d](./hanzo-3d/): 3D representations, geometry, and mesh/point-cloud I/O
- [hanzo-active-inference](./hanzo-active-inference/): finite-state active inference with exact expected free energy (EFE) and Bayesian learning
- [hanzo-learn](./hanzo-learn/): classical statistical learning and ONNX-aligned estimators
- [hanzo-train](./hanzo-train/): distributed heterogeneous training (DiLoCo local SGD, bf16 deltas, bit-identical resume) and DSpark draft trainer; [hanzo-training](./hanzo-training/): config-driven training loops
- [hanzo-seneca](./hanzo-seneca/): multi-stage training pipeline cache allocator and scheduling
- [hanzo-research](./hanzo-research/): crash-safe WAL/spool experiment protocol and autonomous research controller
- [hanzo-datasets](./hanzo-datasets/): datasets and data loaders
- [hanzo-onnx](./hanzo-onnx/): ONNX model evaluation
- [hanzo-ml-pyo3](./hanzo-ml-pyo3/): Python bindings
- [hanzo-ml-examples](./hanzo-ml-examples/) & [hanzo-ml-wasm-examples](./hanzo-ml-wasm-examples/): native and browser examples
- [hanzo-ml-book](./hanzo-ml-book/): user and reference guide book

## FAQ

### Why Hanzo ML?

Serverless inference wants a small binary. A full framework like PyTorch is large enough that spinning
up an instance on a cluster is slow, and Hanzo ML deploys as one lightweight binary instead.

It also takes Python out of the serving path, which removes both the interpreter overhead and the
[GIL](https://www.backblaze.com/blog/the-python-gil-past-present-and-future/) from production.

### Common Errors

#### Missing symbols when compiling with the mkl feature.

If you get some missing symbols when compiling binaries/tests using the mkl
or accelerate features, e.g. for mkl you get:
```
  = note: /usr/bin/ld: (....o): in function `blas::sgemm':
          .../blas-0.22.0/src/lib.rs:1944: undefined reference to `sgemm_' collect2: error: ld returned 1 exit status

  = note: some `extern` functions couldn't be found; some native libraries may need to be installed or have their path specified
  = note: use the `-l` flag to specify native libraries to link
  = note: use the `cargo:rustc-link-lib` directive to specify the native libraries to link with Cargo
```
or for accelerate:
```
Undefined symbols for architecture arm64:
            "_dgemm_", referenced from:
                hanzo_ml::accelerate::dgemm::...
            "_sgemm_", referenced from:
                hanzo_ml::accelerate::sgemm::...
          ld: symbol(s) not found for architecture arm64
```

This is likely due to a missing linker flag that was needed to enable the mkl library. You
can try adding the following for mkl at the top of your binary:
```rust
extern crate intel_mkl_src;
```
or for accelerate:
```rust
extern crate accelerate_src;
```

#### Cannot run the LLaMA examples: access to source requires login credentials

```
Error: request error: https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer.json: status code 401
```

This is likely because you're not permissioned for the LLaMA-v2 model. To fix
this, you have to register on the huggingface-hub, accept the [LLaMA-v2 model
conditions](https://huggingface.co/meta-llama/Llama-2-7b-hf), and set up your
authentication token via `HF_TOKEN` or `huggingface-cli login`.

#### Missing cute/cutlass headers when compiling flash-attn

```
  In file included from kernels/flash_fwd_launch_template.h:11:0,
                   from kernels/flash_fwd_hdim224_fp16_sm80.cu:5:
  kernels/flash_fwd_kernel.h:8:10: fatal error: cute/algorithm/copy.hpp: No such file or directory
   #include <cute/algorithm/copy.hpp>
            ^~~~~~~~~~~~~~~~~~~~~~~~~
  compilation terminated.
  Error: nvcc error while compiling:
```
[cutlass](https://github.com/NVIDIA/cutlass) is provided as a git submodule so you may want to run the following command to check it in properly.
```bash
git submodule update --init
```

#### Compiling with flash-attention fails

```
/usr/include/c++/11/bits/std_function.h:530:146: error: parameter packs not expanded with ‘...’:
```

This is a bug in gcc-11 triggered by the Cuda compiler. To fix this, install a different, supported gcc version - for example gcc-10, and specify the path to the compiler in the NVCC_CCBIN environment variable.
```
env NVCC_CCBIN=/usr/lib/gcc/x86_64-linux-gnu/10 cargo ...
```

#### Linking error on windows when running rustdoc or mdbook tests

```
Couldn't compile the test.
---- .\hanzo-ml-book\src\inference\hub.md - Using_the_hub::Using_in_a_real_model_ (line 50) stdout ----
error: linking with `link.exe` failed: exit code: 1181
//very long chain of linking
 = note: LINK : fatal error LNK1181: cannot open input file 'windows.0.48.5.lib'
```

Make sure you link all native libraries that might be located outside a project target, e.g., to run mdbook tests, you should run:

```
mdbook test hanzo-ml-book -L .\target\debug\deps\ `
-L native=$env:USERPROFILE\.cargo\registry\src\index.crates.io-6f17d22bba15001f\windows_x86_64_msvc-0.42.2\lib `
-L native=$env:USERPROFILE\.cargo\registry\src\index.crates.io-6f17d22bba15001f\windows_x86_64_msvc-0.48.5\lib
```

#### Extremely slow model load time with WSL

This may be caused by the models being loaded from `/mnt/c`, more details on
[stackoverflow](https://stackoverflow.com/questions/68972448/why-is-wsl-extremely-slow-when-compared-with-native-windows-npm-yarn-processing).

#### Tracking down errors

You can set `RUST_BACKTRACE=1` to be provided with backtraces when a hanzo
error is generated.

#### CudaRC error

If you encounter an error like this one `called `Result::unwrap()` on an `Err` value: LoadLibraryExW { source: Os { code: 126, kind: Uncategorized, message: "The specified module could not be found." } }` on windows. To fix copy and rename these 3 files (make sure they are in path). The paths depend on your cuda version.
`c:\Windows\System32\nvcuda.dll` -> `cuda.dll`
`c:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\cublas64_12.dll` -> `cublas.dll`
`c:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\curand64_10.dll` -> `curand.dll`

## License

Hanzo ML is dual-licensed under **MIT OR Apache-2.0**. See [LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), and [NOTICE](NOTICE) for full license texts and third-party attributions.

## Hanzo — the Open AI Cloud

Open source · every language · on-chain settlement. [hanzo.ai](https://hanzo.ai) · [docs.hanzo.ai](https://docs.hanzo.ai)

**SDKs in every language** — [Python](https://github.com/hanzoai/python-sdk) (flagship) · [TypeScript](https://github.com/hanzo-js/sdk) · [Go](https://github.com/hanzo-go/sdk) · [Rust](https://crates.io/crates/hanzo-client) · [C++](https://github.com/hanzo-cpp/sdk) · [Swift](https://github.com/hanzo-swift/sdk) · [Kotlin](https://github.com/hanzo-kt/sdk) · [umbrella](https://github.com/hanzoai/sdk)
