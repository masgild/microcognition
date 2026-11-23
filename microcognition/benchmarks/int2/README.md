# Packed INT2 browser inference

The `?weights=int2-v2` browser profile runs Qwen3.5-0.8B, POTION-base-2M and MS MARCO TinyBERT-L2-v2 using the same weights on WebGPU and WebGL 2. The loading screen waits for Qwen and its one-token chat warm-up. Pyodide and the encoders start in the background. Performance changes target GitHub Pages visitors across browsers, network speeds, and GPU capabilities. Measure cold startup separately from warm decode, and verify WebGL 2 and WebGPU before enabling a new kernel by default. WebGPU has priority. Use `?gpu=webgl` to force the fallback, `?weights=original` for the original Q4/FP32 models, and `?weights=int2-v1` for the first packed release.

## Weights and pruning

| Model | Learned weights | Previously nonzero weights pruned | Packed download, bytes |
| --- | ---: | ---: | ---: |
| Qwen, original-width INT2-v2 | 752,393,024 | 27,478,649 | 394,071,824 |
| POTION | 1,889,792 | 68,550 | 977,537 |
| TinyBERT | 4,386,049 | 151,943 | 2,701,528 |

The offline packer zeros weights with absolute value at or below 4% of the tensor's sampled RMS. It fits up to 2,048 four-value palettes per tensor. Groups with pruned weights use palettes with exact zeros in the corresponding positions. The packer verifies every pruned value. These remain dense tensors with zero-valued connections.

Each quartet has four two-bit indices into one shared palette. Sorted palette order lets the file encode their arrangement as one of 24 permutations. The five-bit permutation and eleven-bit palette selector fit in two bytes per quartet, **four storage bits per weight** before codebooks and headers. Tokenizers and the browser runtime are additional downloads.

Qwen keeps pairs of packed quartets in 32-bit GPU words. Its embedding and output head share weights, and its projection kernels decode palettes inside the dot product. The same kernel source runs as WGSL compute or GLSL ES 3. POTION and TinyBERT expand each quartet to one exactly representable packed word during upload and use backend-specific gather and dense kernels. Small vectors and Qwen's short convolutions decode once for the existing operators.

## Feed-forward pruning

The narrower Qwen file contains 714,644,288 weights and occupies 375,198,000 bytes. It removes 37,748,736 weights and reduces the three FFN projections’ multiply-add count by 14.29%. On the same 1,024 held-out WikiText-2 tokens, perplexity rose from 43.93 to 62.00. Removing whole quartets of channels with frozen codebooks scored 62.13 in a preliminary trial. The experimental build uses the individually ranked mask.

The experimental text model keeps 3,072 of each layer's 3,584 SwiGLU channels. A CPU-only calibration pass through the upstream BF16 model used 15 windows of 64 tokens from synthetic chat, corrections, planning, email, arithmetic, JSON, multilingual and coding turns. For each layer, a channel’s score is its mean squared activation before the down projection times the squared norm of its down-projection column. The 512 lowest scores are removed independently in each layer. Gate and up lose the same rows, and down loses the corresponding columns. The surviving BF16 weights are then quantized. All 248 other packed tensors are copied byte-for-byte.

Run `npm run build:ffn3072` in `microcognition/frontend` to build the static preview. It defaults to the narrower model even on desktop WebGPU. The ordinary build uses the original-width profile. The Pages workflow accepts repository variable `MICROCOGNITION_FFN_WIDTH=3072` for an explicit deployment of the experiment. Each build serves a single INT2-v2 generator. The model URL has a distinct cache key in the preview.

On Intel Gen12LP WebGPU in Chromium, median decode throughput across six 48-token trials rose from **8.07 to 8.74 tokens/s**. Median elapsed generation time fell from **6.48 to 5.97 seconds**. Trials used temperature zero, the same list prompt, a one-token warm-up, and two fresh contexts per width in 3584/3072/3072/3584 order. In one fresh chat UI run per width, Send-to-first-visible-text for “Hi” was **537 vs 519 ms**, and Send-to-finished-reply was **1.89 vs 1.65 s**. The replies had different lengths and the machine had other active workloads.

The full-width control answered a pencil arithmetic prompt correctly and returned bare JSON when requested. The narrower model answered 3 instead of 7 and added Markdown fences to the JSON. On Firefox WebGL 2, the projection oracle passed, but the narrower model also failed the existing 16-token “2 + 2” generation assertion. The original-width build remains the Pages default. [Measurements and replies](ffn3072-results.json)

To reproduce the mask with llama.cpp’s `llama-imatrix` and regenerate the model, use the original-width, GPU-layout INT2-v2 GGUF (SHA-256 `bc22185784f4b7e053e3ae11fba4db9e9ecd6919d63525b52bbf4e9678f00e25`) and the pinned upstream BF16 GGUF:

```sh
scripts=microcognition/scripts/int2
llama-imatrix -m qwen-bf16.gguf -f "$scripts/calibration-chat.txt" -o importance.dat --output-format dat --no-ppl -c 64 -b 64 -ub 64 -t 2 -tb 2 -ngl 0 -dev none --no-op-offload
python3 "$scripts/prune_ffn.py" calibrate qwen-bf16.gguf importance.dat mask.json
python3 "$scripts/prune_ffn.py" build original-width-int2-v2.gguf qwen-3072.gguf --bf16 qwen-bf16.gguf --mask mask.json
```

## Quality

| Check | Original | First INT2 release | 256-palette quartet trial | Original-width INT2-v2 |
| --- | ---: | ---: | ---: | ---: |
| Generation cases passing every check | 8/15 | 0/15 | 6/15 | 8/15 |
| Embedding ranked the relevant passage first | 18/24 | 16/24 | 17/24 | 17/24 |
| Reranker ranked the relevant passage first | 18/24 | 18/24 | 17/24 | 19/24 |
| WikiText-2 perplexity, lower is better | 37.33 | — | — | 43.93 |

For INT2 goal planning, the browser puts the output schema in the system message and leaves the actual user request last. It validates the returned proposal against the same schema before offering it for approval.

The task checks ran on Firefox 159 with WebGL 2, using the existing prompts, settings and seed. The original-width INT2-v2 model recovered both names in the context task and answered the pencil arithmetic correctly. It missed some formal email requirements and omitted assigned action items. The aggregate generation score matches Q4, although the passing cases differ. Perplexity increased 17.7% on a separate 1,024-token sample. These small suites do not establish general quality equivalence. [Prompts, output text and individual scores](quality-results.json)

On an NVIDIA RTX A4000 Laptop GPU the projection checks compare split decode, paired prefill and the tied output head to explicit CPU dot products. They cover all 24 quartet permutations, high palette indices and projections with reordered rows. Both GPU APIs also run a real generation, embedding and ranking request. The independent CPU reference for the sky-color example gives a reranker logit of 9.393195.

## Reproduction

Build the frontend with Node 22 and serve its production directory. The normal build stages checksum-verified assets from Pages. The 3,072 build additionally uses the pinned BF16 weights and the checked-in mask to rebuild the 72 FFN tensors. To regenerate the weights in a fresh checkout, install NumPy 2.2.6 and SciPy 1.15.3 and run:

```sh
python3 microcognition/scripts/int2/stage.py --from-source --version v2
```

Run the browser checks from the repository root. The WebGL smoke test disables WebGPU in Firefox. The WebGPU test accepts the hardware browser environment used in the [fusion benchmark](../webgpu-fusion/README.md).

```sh
node microcognition/benchmarks/int2/smoke.mjs http://localhost:8100/ WebGPU
node microcognition/benchmarks/int2/smoke.mjs http://localhost:8100/ 'WebGL 2'
node microcognition/benchmarks/int2/evaluate.mjs 'http://localhost:8100/?weights=original&gpu=webgl' original.json
node microcognition/benchmarks/int2/evaluate.mjs 'http://localhost:8100/?weights=int2-v2&gpu=webgl' int2.json
```

The independent perplexity check uses llama-cpp-python 0.3.37. Download the WikiText-2 raw test Parquet file and write its text column to UTF-8 with `"\n".join(rows)` and no additional trailing newline. The expected text SHA-256 is recorded in the results. The scorer evaluates the last 64 tokens of 16 evenly spaced 128-token windows. For INT2, the reference decoder writes the reconstructed coefficients with the packed model’s dimensions and the upstream GGUF’s BF16/FP32 tensor types. [Pinned WikiText-2 test data](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

```sh
python3 microcognition/benchmarks/int2/reference_weights.py qwen-bf16.gguf microcognition/frontend/public/int2-v2/qwen.gguf reference.gguf
python3 microcognition/benchmarks/int2/perplexity.py reference.gguf wikitext-test.txt
python3 microcognition/benchmarks/int2/perplexity.py Qwen3.5-0.8B-Q4_0.gguf wikitext-test.txt
```
