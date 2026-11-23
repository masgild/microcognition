# MicroCognition

MicroCognition runs Chat, Write emails, Analyze, Create dataset and Help Me Set Goals directly in a browser on **pure WASM CPU** (`@wllama/wllama` + Pyodide). Localhost and GitHub Pages serve the exact same static build — zero GPU drivers, zero shader compilation, works on desktops, iOS, and Android.

## Run locally

Use Node.js 22 with npm and Python 3. From the repository root run:

```bash
./run.sh
```

Open **http://127.0.0.1:8100/**. The script builds the exact same static artifact as GitHub Pages and serves it on localhost with HTTP/1.1 Range requests and COOP/COEP headers for multi-threaded WebAssembly. Set `MICROCOGNITION_PORT` to change the port. The first visit downloads the SmolLM2-360M-Instruct Q8_0 weights (386 MB) and `wllama.wasm` (9.8 MB).

## Architecture

| Role | Model (Pure WASM CPU) | Responsibility |
|---|---|---|
| Orchestrator | SmolLM2-360M-Instruct (`Q8_0`) | Maintains the objective, chooses among constrained actions and approves or requests revision. |
| Interpreter | POTION-base-2M (`potion.mci`) | Embeds user input on CPU and compares with intent prototypes. |
| Evaluator | MS MARCO TinyBERT-L2-v2 (`tinybert.mci`) | Scores passage relevance on CPU. |
| Generator | Shared SmolLM2-360M-Instruct WASM instance | Produces email drafts, chat replies, analysis, and dataset rows on CPU. |

## GitHub Pages deployment

Choose **GitHub Actions** in the repository’s Pages settings and run [deploy-pages.yml](.github/workflows/deploy-pages.yml). Localhost and GitHub Pages run the exact same 1-to-1 static bundle: `wllama.wasm` for SmolLM2-360M-Instruct CPU inference, JS CPU encoders for POTION and TinyBERT, and Pyodide + SQLite in a worker.

## Verification

From `microcognition/frontend` (Node 22 and Python 3):

```bash
npm test
npm run build
npm run test:browser
```

## CPU chat benchmark

With the app running locally, run the following from `microcognition/frontend`.

```bash
npx playwright install chromium
npm run benchmark:chat -- http://127.0.0.1:8100/ chat-results.json
```

The benchmark sends four three-turn conversations through the chat UI in headless Chromium with the GPU disabled. Each conversation starts in a fresh browser context after the workspace reports ready. It times submission to the first visible answer text and to the complete reply on the browser clock. The JSON records the rendered answers, model, thread count and available prompt-cache counters. The first nine prompts have exact short-answer checks. The final three exercise explanation, prediction and summarization.

On an Intel Core i9-11950H, Chromium 159 produced the following medians across 12 turns. The content score allows extra wording. The exact-answer score also requires the requested format on the nine short-answer prompts.

| Model | WASM threads | First text | Follow-up first text | Complete reply | Content correct | Exact short answers |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B Q4_0 | 4 | 4.98 s | 4.68 s | 6.30 s | 7/12 | 2/9 |
| SmolLM2-360M-Instruct Q4_0 | 8 | 1.89 s | 1.94 s | 2.80 s | 6/12 | 0/9 |
| SmolLM2-360M-Instruct Q8_0 | 4 | 1.55 s | 1.55 s | 2.32 s | 9/12 | 3/9 |
| SmolLM2-360M-Instruct Q8_0 | 8 | 1.33 s | 1.35 s | 2.07 s | 9/12 | 3/9 |

SmolLM2 Q8_0 answered the initial pencil calculation correctly and missed the follow-up subtraction. The original Qwen build also reported cached prefixes on follow-up turns. Latency varies with prompt length, available threads, and device load. [Prompts, responses, cache counts and timings](microcognition/benchmarks/cpu-chat-results.json)
