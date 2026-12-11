# MicroCognition

```
   /\_____/\
  /  o   o  \
 ( ==  ^  == )
  )         (
 (           )
( (  )   (  ) )
(__(__)_(__)__)
```
A micro experiment in running a modular language model system entirely in the browser on a CPU fully locally.

## Architecture

| Component    | Model                                   |
| ------------ | --------------------------------------- |
| Orchestrator | SmolLM2-360M-Instruct                   |
| Generator    | SmolLM2-360M-Instruct (shared instance) |
| Interpreter  | POTION-base-2M                          |
| Evaluator    | MS MARCO TinyBERT-L2-v2                 |

Inference runs through wllama and WebAssembly, orchestration through Python and Pyodide, and conversation storage through SQLite. No backend or external inference API.

## Performance

Intel i9-11950H, Chromium, SmolLM2 Q8_0. Median measurements over 12 conversational turns per configuration.

| CPU threads | Tokens/s | First token | Total response |
| ----------- | -------: | ----------: | -------------: |
| 1           |     10.8 |      2.01 s |         3.74 s |
| 2           |     17.8 |      1.24 s |         2.44 s |
| 4           |     28.1 |      0.66 s |         1.43 s |

Arithmetic remains a work in progress :).

[Benchmark results](microcognition/benchmarks/pages-cpu-threads.json)

## Demo

[MicroCognition on GitHub Pages](https://masgild.github.io/microcognition/).
