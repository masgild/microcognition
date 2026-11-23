# MicroCognition

MicroCognition runs Chat, Write emails, Analyze, Create dataset and Help Me Set Goals directly in a browser on **pure WASM CPU** (`@wllama/wllama` + Pyodide). Localhost and GitHub Pages serve the exact same static build — zero GPU drivers, zero shader compilation, works on desktops, iOS, and Android.

## Run locally

Use Node.js 22 with npm and Python 3. From the repository root run:

```bash
./run.sh
```

Open **http://127.0.0.1:8100/**. The script builds the exact same static artifact as GitHub Pages and serves it on localhost with HTTP/1.1 Range requests and COOP/COEP headers for multi-threaded WebAssembly. Set `MICROCOGNITION_PORT` to change the port. The first visit downloads the SmolLM2-360M-Instruct Q4_0 weights (230 MB) and `wllama.wasm` (9.8 MB).

## Architecture

| Role | Model (Pure WASM CPU) | Responsibility |
|---|---|---|
| Orchestrator | SmolLM2-360M-Instruct (`Q4_0`) | Maintains the objective, chooses among constrained actions and approves or requests revision. |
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
