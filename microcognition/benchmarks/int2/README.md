# Packed CPU encoders

| Model | Learned weights | Previously nonzero weights pruned | Packed download, bytes |
| --- | ---: | ---: | ---: |
| POTION | 1,889,792 | 68,550 | 977,537 |
| TinyBERT | 4,386,049 | 151,943 | 2,701,528 |

The offline packer zeros weights with absolute value at or below 4% of the tensor's sampled RMS. It fits up to 2,048 four-value palettes per tensor. Groups with pruned weights use palettes with exact zeros in the corresponding positions. The packer verifies every pruned value. These remain dense tensors with zero-valued connections.

Each quartet has four two-bit indices into one shared palette. Sorted palette order lets the file encode their arrangement as one of 24 permutations. The five-bit permutation and eleven-bit palette selector fit in two bytes per quartet, **four storage bits per weight** before codebooks and headers. Tokenizers and the browser runtime are additional downloads.

Rebuild the verified encoder files from the upstream checkpoints with NumPy 2.2.6 and SciPy 1.15.3 installed.

```sh
python3 microcognition/scripts/int2/stage.py --from-source
```

With the local build running, evaluate embedding and reranking on the labeled passage pairs.

```sh
node microcognition/benchmarks/int2/evaluate.mjs http://127.0.0.1:8100/ retrieval-results.json
```
