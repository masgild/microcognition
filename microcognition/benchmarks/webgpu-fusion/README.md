# Residual addition and RMSNorm in Qwen3.5-2B

**Decision.** Keep the shipped WebGPU fusion policy. It reduced median end-to-end request latency by **16.4%** on the tested RTX A4000 Laptop GPU. Every pair cleared the 5% threshold, with reductions from 15.8% to 17.2%. The WebGPU path already enables this kernel by default. The public app continues to use its requested WebGL backend.

## Measurements

| Metric | WebGPU baseline | WebGPU fused | Improvement |
| --- | ---: | ---: | ---: |
| TTFT | 195.5 ms | 187.0 ms | 4.3% lower median |
| Decode latency/token | 10.80 ms | 8.79 ms | 18.6% lower |
| Decode tokens/sec | 92.60 | 113.77 | 22.9% higher |
| GPU compute dispatches per 128-token request | 39,328 | 38,805 | 523 fewer (1.33%) |
| GPU memory tracked at completion | 1,554.53 MiB | 1,554.53 MiB | 0 MiB |
| Whole request | 1,557.1 ms | 1,301.5 ms | 16.4% lower |
| Whole request / 128 tokens | 12.16 ms | 10.17 ms | 16.4% lower |

TTFT improved in three of five pairs. The consistent gain came during decode. A separate reference run on the app's WebGL backend measured 187.1 ms TTFT, 12.46 ms/decode token, 80.28 decode tokens/s and 1,757.3 ms per request. That backend used graphics draws and recorded zero WebGPU compute dispatches. Its tracked allocation was 1,570.31 MiB. [Raw WebGPU measurements](webgpu-results.json) · [Raw WebGL measurements](webgl-results.json)

## Correctness

A separate, untimed request replayed both implementations on the same live activation tensors at four prompt and six decode boundaries, across layers and decode positions. The four prompt sites used the same tuned fallback. All six decode sites used the native shader in fused mode. The 12,288 decoded residual components matched exactly, as did the packed learned-weight output at the five decode sites that produced it.

The check reconstructed unit-weight RMSNorm from each GPU's stored sum of squares, and compared both with a double-precision CPU reduction over the residual. The elementwise tolerance was `1e-5 + 1e-4 × abs(reference)`. Maximum baseline-to-fused normalized error was **1.04e-6** (rounded up), and the worst deviation from the CPU result was below **9.1e-7**. All diagnostic readbacks occurred outside timed trials.

The seeded samples were repeatable within each mode but produced different continuations. An untimed run forced each baseline token into the fused run, keeping all 128 token histories identical. Across the 248,070 vocabulary logits at each position, the most likely token agreed **128/128** times. Maximum per-position KL divergence was **8.13e-6 nats** (limit `1e-4`), and maximum absolute logit difference was 0.0205. The timed results include natural sampling. This experiment covers one model, prompt, device and browser.

## What runs

The [Pages model provider](../../frontend/src/browser/models.ts) selects WebGL 2 explicitly. Its locked dependency, `webgllm@0.3.8`, also provides a WebGPU engine. In that engine, the two `Engine.addNormed` calls per transformer block update the residual after the operator and after the feed-forward network. For this pre-norm Qwen model the next layer needs both the residual and its normalization.

The original path calculates the residual, partial sums of its squares and, where needed, a packed copy multiplied by the next norm's learned weights. The existing native WGSL shader calculates these outputs with one workgroup reduction per row. The next projection consumes the reciprocal RMS, so neither path needs to materialize a standalone normalized vector. Both represent the same mathematical operation. Floating-point reduction order can change. The original path can also coalesce multiple output regions into a dispatch.

The benchmark toggles only `TUNING.fusedAdd` between `0` (original passes) and its shipped value `3` (native decode, adapter-tuned prefill). The tuned policy on this GPU kept the original prompt path. Implementation references in the installed dependency are `src/engine.ts` (`addNormed`, `sumsInOne`, `workgroupFusions`), `src/gpu/native.ts` (`fusedAdd`), `src/gpu/kernels.ts` (`addNormed`, `rmsOfAdd`, `addScaled`, `RMS_SCALE`), and `src/gpu/webgpu.ts` (dispatch encoding).

## Method

- Chrome for Testing 156.0.8078.4, Linux, NVIDIA RTX A4000 Laptop GPU, 8 GiB, driver 580.178.04. Both WebGPU variants used the same browser process, hardware Vulkan device, loaded model and startup tuning.
- Model file `Qwen3.5-2B-Q4_0.gguf`, 1,214,873,856 bytes, SHA-256 `cd70221bebaee0503e0f6717e174250cd7825aa88438b3aabec9ad55731d9bb1`. The chat request used a 4,096-token context window, the same 60-token formatted prompt, temperature 0.35, seed 42 and reasoning disabled. Each completion generated 128 tokens. The raw reports include the full prompt, completions and hashes.
- One full-length warm-up per mode, then five pairs ordered baseline/fused, fused/baseline, baseline/fused, fused/baseline, baseline/fused. Each request reset chat state and used zero cached prompt tokens. Model load and warm-up are excluded. Values in the comparison are medians of five trials per mode.
- TTFT comes from the runtime's first-token clock. Decode latency/token is `decode_ms / 127` and decode throughput is its reciprocal in tokens/s. The initial prompt yields the first token. Request wall time measures the caller's entire non-streaming completion, including prompt processing and delivery. End-to-end latency is the primary decision metric.
- The worker counts actual WebGPU dispatch encoder calls (direct and indirect). GPU memory is the runtime's tracked live allocation at request completion, in MiB. Driver allocations, pipeline caches, transient peak usage and physical VRAM residency are outside this counter.
- The separate WebGL reference used the same GPU, browser version, weights, prompt and sampling options. Chrome used a headless OpenGL configuration for WebGL and a headed Vulkan configuration for WebGPU. Only the paired WebGPU measurements isolate fusion.

## Reproduction

Install the locked frontend dependencies with Node 22 and supply a Chromium executable with hardware WebGPU. The first invocation downloads the model. Run from the repository root.

```bash
npm ci --prefix microcognition/frontend
cd microcognition/benchmarks/webgpu-fusion
export CHROME_BIN=/path/to/chrome
export BENCH_PROFILE="$(mktemp -d)"
node run.mjs webgpu /tmp/webgpu-results.json
node run.mjs webgl /tmp/webgl-results.json
```

To reproduce this Linux NVIDIA launch configuration, set the following environment before running the commands. The WebGPU run needs a graphical display. The reference run selects OpenGL with `GL_REFERENCE=1`.

```bash
export NVIDIA_VULKAN=1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
node run.mjs webgpu /tmp/webgpu-results.json
GL_REFERENCE=1 node run.mjs webgl /tmp/webgl-results.json
```

[run.mjs](run.mjs) builds a standalone harness in a temporary directory, serves it on localhost and saves every trial. [index.html](index.html) loads [client.js](client.js), which runs the model through the normal chat API. [worker.js](worker.js) selects the existing paths, counts dispatches and performs untimed numerical checks. The files in this directory are independent of the application bundle.
