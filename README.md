# MicroCognition

[Open MicroCognition on GitHub Pages](https://masgild.github.io/microcognition/). Chat runs entirely in your browser. Each turn goes through the Python chat orchestrator in a Pyodide worker, with SmolLM2 running on WebAssembly CPU and the conversation saved in browser SQLite.

The default chat instructions and persona live in [SOUL.md](microcognition/configs/SOUL.md). The shared generator builds the system message for each turn using those instructions, the conversation’s approved persona and any applicable task guidance.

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
PAGES_URL=https://masgild.github.io/microcognition/ npm run test:browser
```

## CPU chat benchmark

To benchmark the published app, run the following from `microcognition/frontend`.

```bash
npx playwright install chromium
npm run benchmark:chat -- https://masgild.github.io/microcognition/ chat-results.json
```

The benchmark sends four three-turn conversations through the chat UI in headless Chromium with the GPU disabled. Each conversation starts in a fresh browser context after the workspace reports ready. It times submission to the first visible answer text and to the complete reply on the browser clock. The JSON records the rendered answers, model, thread count and available prompt-cache counters. The first nine prompts have exact short-answer checks. The final three exercise explanation, prediction and summarization.

Before the browser shortcut was removed, Chromium 159 on an Intel Core i9-11950H produced the following medians across 12 turns. The content score allows extra wording. The exact-answer score also requires the requested format on the nine short-answer prompts.

| Model | WASM threads | First text | Follow-up first text | Complete reply | Content correct | Exact short answers |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M-Instruct Q4_0 | 8 | 1.89 s | 1.94 s | 2.80 s | 6/12 | 0/9 |
| SmolLM2-360M-Instruct Q8_0 | 4 | 1.55 s | 1.55 s | 2.32 s | 9/12 | 3/9 |
| SmolLM2-360M-Instruct Q8_0 | 8 | 1.33 s | 1.35 s | 2.07 s | 9/12 | 3/9 |

SmolLM2 Q8_0 answered the initial pencil calculation correctly and missed the follow-up subtraction. Latency varies with prompt length, available threads, and device load. [Prompts, responses, cache counts and timings](microcognition/benchmarks/cpu-chat-results.json)
