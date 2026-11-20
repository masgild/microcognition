# Packed INT2 browser inference

The `?weights=int2-v2` browser profile runs Qwen3.5-0.8B, POTION-base-2M and MS MARCO TinyBERT-L2-v2 using the same weights on WebGPU and WebGL 2. The landing page prepares all three models before opening the workspaces. WebGPU has priority. Use `?gpu=webgl` to force the fallback, `?weights=original` for the original Q4/FP32 models, and `?weights=int2-v1` for the first packed release.

## Weights and pruning

| Model | Learned weights | Previously nonzero weights pruned | Packed download, bytes |
| --- | ---: | ---: | ---: |
| Qwen | 752,393,024 | 27,478,649 | 394,071,760 |
| POTION | 1,889,792 | 68,550 | 977,537 |
| TinyBERT | 4,386,049 | 151,943 | 2,701,528 |

The offline packer zeros weights with absolute value at or below 4% of the tensor's sampled RMS. It fits up to 2,048 four-value palettes per tensor. Groups with pruned weights use palettes with exact zeros in the corresponding positions. The packer verifies every pruned value. These remain dense tensors with zero-valued connections.

Each quartet has four two-bit indices into one shared palette. Sorted palette order lets the file encode their arrangement as one of 24 permutations. The five-bit permutation and eleven-bit palette selector fit in two bytes per quartet, **four storage bits per weight** before codebooks and headers. The complete three-model download is 397,750,825 bytes. Tokenizers and the browser runtime are additional downloads.

Qwen keeps pairs of packed quartets in 32-bit GPU words. Its embedding and output head share weights, and its projection kernels decode palettes inside the dot product. The same kernel source runs as WGSL compute or GLSL ES 3. POTION and TinyBERT expand each quartet to one exactly representable packed word during upload and use backend-specific gather and dense kernels. Small vectors and Qwen's short convolutions decode once for the existing operators.

## Quality

| Check | Original | First INT2 release | 256-palette quartet trial | Default INT2 |
| --- | ---: | ---: | ---: | ---: |
| Generation cases passing every check | 8/15 | 0/15 | 6/15 | 8/15 |
| Embedding ranked the relevant passage first | 18/24 | 16/24 | 17/24 | 17/24 |
| Reranker ranked the relevant passage first | 18/24 | 18/24 | 17/24 | 19/24 |
| WikiText-2 perplexity, lower is better | 37.33 | — | — | 43.93 |

For INT2 goal planning, the browser puts the output schema in the system message and leaves the actual user request last. It validates the returned proposal against the same schema before offering it for approval.

The task checks ran on Firefox 159 with WebGL 2, using the existing prompts, settings and seed. The default INT2 model recovered both names in the context task and answered the pencil arithmetic correctly. It missed some formal email requirements and omitted assigned action items. The aggregate generation score matches Q4, although the passing cases differ. Perplexity increased 17.7% on a separate 1,024-token sample. These small suites do not establish general quality equivalence. [Prompts, output text and individual scores](quality-results.json)

On an NVIDIA RTX A4000 Laptop GPU the projection checks compare split decode, paired prefill and the tied output head to explicit CPU dot products. They cover all 24 quartet permutations, high palette indices and projections with reordered rows. Both GPU APIs also run a real generation, embedding and ranking request. The independent CPU reference for the sky-color example gives a reranker logit of 9.393195.

## Reproduction

Build the frontend with Node 22 and serve its production directory. The normal build stages checksum-verified assets from Pages. Staging an older INT2-v2 Qwen file requires NumPy to interleave its projection weights. To regenerate the weights in a fresh checkout, install NumPy 2.2.6 and SciPy 1.15.3 and run:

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

The independent perplexity check uses llama-cpp-python 0.3.37. Download the WikiText-2 raw test Parquet file and write its text column to UTF-8 with `"\n".join(rows)` and no additional trailing newline. The expected text SHA-256 is recorded in the results. The scorer evaluates the last 64 tokens of 16 evenly spaced 128-token windows. For INT2, the reference decoder writes the reconstructed coefficients into a copy of the upstream GGUF using its original BF16/FP32 tensor types. [Pinned WikiText-2 test data](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

```sh
python3 microcognition/benchmarks/int2/reference_weights.py qwen-bf16.gguf microcognition/frontend/public/int2-v2/qwen.gguf reference.gguf
python3 microcognition/benchmarks/int2/perplexity.py reference.gguf wikitext-test.txt
python3 microcognition/benchmarks/int2/perplexity.py Qwen3.5-0.8B-Q4_0.gguf wikitext-test.txt
```
