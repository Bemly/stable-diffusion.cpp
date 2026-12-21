# SageAttention

`--sage-attn` enables native CUDA SageAttention in the diffusion model, including
the high-noise diffusion model when present. Python, PyTorch, and Triton are not
required at build time or runtime.

With `--attn-type sage`, each diffusion device selects its highest supported
version. Specify a version to force that kernel, for example `--attn-type sage2`
or `--attn-type diffusion=sage3`.
An unavailable forced version fails at diffusion model load time. Unsupported
layers on a supported device still fall back to flash attention.

## HIP

Use a [HIP build](../build.md#build-with-hipblas) with patched GGML and a
matching wave32 GPU target. The compiler must support the corresponding WMMA
instructions. SageAttention2 also requires FP8 conversion and FP8 WMMA support.

| Option | RDNA3 and RDNA3.5 | RDNA4 (gfx1200, gfx1201) |
| --- | --- | --- |
| `sage` | SageAttention1 | SageAttention2 when compiled with FP8 support, otherwise SageAttention1 |
| `sage1` | INT8 QK, FP16 PV | INT8 QK, FP16 PV |
| `sage2` | Unavailable | INT8 QK, FP8 PV |
| `int8` | INT8 QK, INT8 PV | INT8 QK, INT8 PV |
| `sage2++`, `sage3` | Unavailable | Unavailable |

All HIP modes support unmasked layers with head dimensions 1 through 128.
They smooth K and quantize Q and K per token. SageAttention2 and INT8
attention quantize V per channel. INT8 attention also centers V.
The default `--attn-type auto` keeps the usual flash attention selection.

## CUDA

| Version | GPU and build requirements | Implementation |
| --- | --- | --- |
| `sage3` | SM120a with CUDA 12.8+ or SM121a with CUDA 12.9+ | [SageAttention3](https://github.com/thu-ml/SageAttention/tree/main/sageattention3_blackwell) with NVFP4 Q/K and probability/value products, FP32 accumulation |
| `sage2++` | SM89 or newer except SM90, CUDA 12.8+ | Per-thread INT8 Q/K, FP8 PV, FP16 instruction accumulation with an FP32 buffer |
| `sage2` | SM89 or newer, CUDA 12.4+ | Per-thread INT8 Q/K, FP8 PV, two-level FP32 accumulation |
| `sage1` | SM80 or newer, CUDA 12.0+ | Per-warp INT8 Q/K, FP16 PV compatibility path |

SageAttention3 uses a scale per 16 values. It centers K per head and Q per
128 queries, and adds the query-mean correction before softmax. On compatible
Blackwell builds, `sage` and `--sage-attn` can therefore produce different results
than older builds. Use `sage2++` to keep the previous Blackwell kernel.
The default `--attn-type auto` does not enable SageAttention.

The FP8 paths smooth K, quantize V per channel, and pad and permute V for FP8
Tensor Cores. The 2++ path uses the upstream V scale limit of 2.25 to avoid
overflow in its FP16 instruction accumulator. The public output remains FP32.
The FP8 paths use the upstream **INT8** SageAttention2/2++ variants; the paper's INT4
variant and Hopper-specific WGMMA kernel are not implemented here.

## Build

For CUDA, use the bundled patched GGML, CUDA Toolkit 12.0 or newer, and an NVIDIA GPU with
compute capability 8.0 or newer. Compile kernels for the GPU being used.

```sh
cmake -S . -B build -DSD_CUDA=ON -DSD_USE_UPSTREAM_GGML=OFF
cmake --build build --config Release
```

No separate SageAttention build option is needed. Upstream GGML builds do not
support it. A system GGML must include the matching patched API and GPU
backend. Requesting a SageAttention version or `int8` with an unavailable build or diffusion
device reports an error when the diffusion model loads. Building with CUDA 12.4 selects SageAttention2 on an RTX 4090;
rebuild with CUDA 12.8 or newer to use SageAttention2++.
For an RTX 50 series GPU, use `-DCMAKE_CUDA_ARCHITECTURES=120a-real` when
cross-compiling. Generic PTX from an older GPU cannot enable SageAttention3.

## Use

Add `--attn-type sage` to enable SageAttention or `--attn-type int8` for INT8
attention. Other modules use automatic flash attention selection; module
assignments such as `--attn-type int8,te=off` still apply. See
[Backend selection](backend.md#attention-type---attn-type) for the merge rules.
For example, from the build directory:

```powershell
.\bin\Release\sd-cli.exe -M vid_gen --diffusion-model  ..\models\diffusion_models\Wan2.2-T2V-A14B-LowNoise-Q8_0.gguf --high-noise-diffusion-model  ..\models\diffusion_models\Wan2.2-T2V-A14B-HighNoise-Q8_0.gguf --vae ..\models\vae\wan_2.1_vae.safetensors --t5xxl ..\models\text_encoders\umt5-xxl-encoder-Q8_0.gguf  -p "a lovely cat" --cfg-scale 3.5 --sampling-method euler --steps 10 --high-noise-cfg-scale 3.5 --high-noise-sampling-method euler --high-noise-steps 8 -v -n "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，
形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" -W 832 -H 480 --offload-to-cpu --video-frames 33 --sage-attn
```

SageAttention currently handles unmasked attention with head dimensions from
1 through 128, including grouped-query attention, different query/key lengths,
and multiple batches. Dimensions below 64 are zero-padded to 64; dimensions
between 65 and 127 are zero-padded to 128. The original softmax scale is preserved,
and the output is cropped back to the original dimension. Other attention
operations in the diffusion model use FlashAttention.
SageAttention takes precedence over FlashAttention in diffusion. Existing attention scaling overrides remain effective.

Attention quantization changes numerical results. Compare image quality and
end-to-end generation time using the same seed, dimensions, and sampling
settings. Compare sampling steps after the first step for warmed-up inference
speed, and report model loading and first-step initialization separately.
Quantization, smoothing, and format conversion costs are included in generation
time, so short sequences may not benefit.

Library callers set `sd_ctx_params_t.sage_attn = true` before `new_sd_ctx()`,
like `diffusion_flash_attn`. Context creation fails if the requested feature is
unavailable. Initialize the parameter structure with `sd_ctx_params_init()`.
Rebuild library callers against the updated public header.
