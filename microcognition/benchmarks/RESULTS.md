# Native CPU benchmark

Measured on an Intel Core i9-11950H under Linux. Each configuration started in a fresh Python process with eight llama.cpp threads and one ONNX Runtime thread. Files were already on disk. Peak RSS is the Linux process high-water mark before the independent relevance readout.

| Runtime path | Checks passed | Model load | Median turn | Peak RSS | Role invocations, five turns |
|---|---:|---:|---:|---:|---:|
| Direct generation | 3/5 | 207 ms | 1.13 s | 712 MiB | 5 |
| Interpreter + generation | 4/5 | 345 ms | 1.38 s | 746 MiB | 10 |
| Interpreter + evaluator + generation | 4/5 | 359 ms | 1.40 s | 769 MiB | 14 |
| Full controller, Q4_K_M / UINT8 | 5/5 | 379 ms | 2.42 s | 794 MiB | 26 |
| Full controller, FP16 / FP32 | 5/5 | 404 ms | 3.44 s | 1516 MiB | 26 |

The five turns requested an opinion, supplied its topic, drafted a Friday meeting email to Jo, shortened that draft, and asked a science question. The checks measured clarification, topic continuity, email details and length reduction, and the presence of the correct scattering mechanism. Every variant received the same local science reference. The direct path missed the clarification and shorter-draft checks. The quantized controller used a second generation attempt on the revision. These are task-specific regression fixtures. No blinded human preference study or broad factual-accuracy evaluation was performed.

| Full Q4_K_M turn | Interpretation | Controller inference calls (wall) | Evaluator | Generator | Total |
|---|---:|---:|---:|---:|---:|
| Give me a hot take. | 1.0 ms | 0.0 ms | 0.0 ms | 225.3 ms | 227.7 ms |
| Politics. | 0.5 ms | 987.0 ms | 2.8 ms | 1516.6 ms | 2507.9 ms |
| Write a professional email asking Jo for a meeting on Friday. | 0.5 ms | 928.2 ms | 2.1 ms | 1462.7 ms | 2394.2 ms |
| Make it shorter. | 0.4 ms | 978.4 ms | 3.1 ms | 4257.5 ms | 5240.7 ms |
| Why is the sky blue? | 0.5 ms | 1149.1 ms | 2.9 ms | 1271.1 ms | 2424.5 ms |

The role times sum actual measured calls, including retries. Total time includes scheduling and policy checks. Load time excludes prototype precomputation. Role invocations count per-turn interpreter passes, ranking calls and shared-model completions. Benchmark JSON includes full outputs, independent uncalibrated relevance logits and startup-to-ready timings. The larger precision reference changes both Qwen and the evaluator together. It cannot isolate the quality effect of either change alone.

The original Qwen checkpoint reports 494,032,768 learned parameters. The GGUF stores both token embeddings and the output matrix with shape 896 × 151,936. llama.cpp counts 630,167,424 elements. The worker artifacts contain 1,889,792 POTION parameters and 4,386,049 TinyBERT parameters. This gives approximately 500.3M unique original model parameters, with one shared Qwen instance. [Original Qwen checkpoint metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct/revision/7ae557604adf67be50417f59c2c2f167def9a775)

Reproduce from the repository root after preparing the optional precision reference.

```bash
.cache/backend-env/bin/python microcognition/benchmarks/architecture.py --reference
```
