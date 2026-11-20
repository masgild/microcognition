# Packed INT2 browser inference

The regular app selects WebGPU first and can fall back to WebGL 2. The experimental `?weights=int2` profile uses the same three packed artifacts on both backends. Model downloads are lazy. No server performs inference.

Qwen's WebGLLM loader repacks eight two-bit codes and their palette index into one GPU word. Each RGBA32UI texel serves four output channels. The projection shader fetches an activation group once and decodes the weights inside the dot product. The loader combines projection matrices in the order required by the original architecture, including Qwen's attention gates. The token embedding and tied output projection share their weight textures. WebGLLM translates these kernels into WGSL compute for WebGPU and executes them as GLSL fragment shaders on WebGL 2. Its original self-checks run on the packed pipeline.

POTION and TinyBERT use TensorFlow.js with WGSL or GLSL gather and dense kernels. A 24-bit group word fits exactly in a 32-bit float. Small learned vectors and Qwen's short-convolution coefficients are decoded once for the existing operators. The large matrices remain packed throughout inference. Each file uses three bits per weight for the two-bit codes plus the group palette ID, before codebooks and container metadata. The GPU layout uses four bits per matrix weight plus palettes.

## Verification

On an NVIDIA RTX A4000 Laptop GPU, hardware WebGPU and Firefox WebGL 2 both loaded the real three-model profile, generated text, returned a normalized 64-dimensional embedding and scored a query/passage pair. The rank scores were 5.656456 and 5.656460. The independent projection test gave zero maximum absolute error for split decode, paired prefill and the tied output head on both APIs, including rows reordered across two input matrices. WebGLLM also compares sampled embedding rows and head logits against its CPU reference during model initialization.

| Quality check, Firefox 159 with WebGL 2 | Original | INT2 |
| --- | ---: | ---: |
| Generation cases passing all checks | 8/15 | 0/15 |
| Embedding ranked the relevant passage first | 18/24 | 16/24 |
| Reranker ranked the relevant passage first | 18/24 | 18/24 |

The original weights are the default. The packed generator failed all 15 existing quality checks. Timing from the short execution smoke test is insufficient for a comparative latency claim. [Prompts, outputs and scores](quality-results.json)

## Reproduction

Build the frontend with Node 22 and serve its production directory. The normal build stages checksum-verified packed artifacts from Pages. To reproduce the assets from the pinned upstream checkpoints, use Python with NumPy 2.2.6 and run `python3 microcognition/scripts/int2/stage.py --from-source` in a checkout without staged weights.

Run the following from the repository root against the served URL. Both smoke tests execute the deployed model provider. The WebGL test disables WebGPU in Firefox to exercise the automatic fallback. The WebGPU test accepts the same hardware browser environment as the [fusion benchmark](../webgpu-fusion/README.md).

```sh
node microcognition/benchmarks/int2/smoke.mjs http://localhost:8100/ WebGPU
node microcognition/benchmarks/int2/smoke.mjs http://localhost:8100/ 'WebGL 2'
node microcognition/benchmarks/int2/evaluate.mjs 'http://localhost:8100/?gpu=webgl' original.json
node microcognition/benchmarks/int2/evaluate.mjs 'http://localhost:8100/?weights=int2&gpu=webgl' int2.json
```
