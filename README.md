# MicroCognition

MicroCognition runs Chat, Write emails, Analyze, Create dataset and Help Me Set Goals directly in a browser. Localhost and GitHub Pages serve the same static build. Both run the Python workflows and SQLite in a Pyodide worker and perform inference on the device using WebGPU where available, with WebGL 2 as the fallback.

## Run locally

Use Node.js 22 with npm and Python 3. From the repository root run:

```bash
./run.sh
```

Open **http://127.0.0.1:8100/**. The script installs frontend dependencies if needed, builds the same static artifact as GitHub Pages, and serves it on localhost. Set `MICROCOGNITION_PORT` to change the port. The first visit downloads the packed Qwen3.5-0.8B INT2 weights (394 MB, or Q4_0 on capable desktop WebGPU adapters). Each origin has its own model cache and SQLite workspace. Developer inspection shows the model, device and measured timings for a turn.

## Help Me Set Goals

Open **Help Me Set Goals** on the landing page. Add a goal, record a habit completion, or create an independent task in a daily, weekly, or custom list. Goals show both manual progress and completed subtasks. **Explore Goals** offers 30 editable presets in ten categories. Select an item there to discuss it with Micro, break it into tasks, or propose a priority change. Review each proposed change and choose **Approve** or **Dismiss**. Planning preferences and recent discussion are saved with the workspace.

The goal workspace uses the browser-owned SQLite database. Routine edits, completions, and workspace reminders run without inference. Open-ended planning uses the shared Qwen Generator. Workspace reminders are checked while the app tab is open.

## Personalize Micro in Chat

Micro is a cat. The default voice is curious, observant and dry, with room for a straight answer when a joke would get in the way. Open Chat and try **“Be less sarcastic and keep your replies short.”** Micro shows the complete proposed SOUL. Reply **“approve”** to use it, describe an edit, or say **“cancel”**. A one-turn instruction such as “Be formal for this reply” applies to that reply.

For a guided setup, say **“Customize your personality.”** Micro asks about communication, relationship, personality and boundaries. You can supply several preferences together, skip a question, or say **“draft now”** at any point. **“Reset your personality”** previews the bundled default for approval. The setup recognizes English phrasing for supported preferences, including reply language, name, role, humor, tone and corrections. The cat identity carries through name and voice changes.

The browser keeps one conversation ID per origin. Approval saves the Markdown SOUL under that ID. Clearing the conversation removes its history and unfinished draft and keeps its approved SOUL for the next chat. [Default SOUL](microcognition/configs/SOUL.md)

### How a turn uses the SOUL

Ordinary Chat uses the Interpreter and thread manager. The scheduler retrieves the cached SOUL, gathers relevant conversation context, and sends both to the shared Qwen Generator in separate message roles. Safety checks take priority over voice preferences. Distress calls for a calm, practical reply. Simple turns use one Qwen generation and skip controller inference and TinyBERT ranking.

The bootstrap skill loads on a direct customization request or a reply to an active setup. Its four-phase conversation and bounded style rules are executable Python. Questions, previews, edits and approvals need no model calls. Only a direct approval of the displayed draft activates its rules. The browser sends the revision it saw to detect stale approvals across tabs. [Bootstrap implementation](microcognition/backend/components/bootstrap_soul.py)

SQLite keeps three distinct records. The profile holds the approved Markdown and pending draft. Conversation memory holds topics and facts. The chat ledger records the latest operation and resource use. Approval commits the profile, visible exchange and ledger together. Bootstrap exchanges remain visible in Chat and are excluded from Qwen dialogue history, compaction and topic retrieval. Retrieved material has no path to the profile writer.

## Architecture

| Role | Model (WebGPU / WebGL 2) | Responsibility |
|---|---|---|
| Orchestrator | Qwen3.5-0.8B (INT2-v2 / Q4_0) | Maintains the objective, chooses among constrained actions and approves or requests revision. The controller applies deterministic budgets, correction handling and fast paths. |
| Interpreter | POTION-base-2M (`potion.mci` / FP32) | Embeds the original input and compares it with intent prototypes. Dialogue rules identify clarifications, revisions and corrections. The trace labels the learned similarities and heuristic matches. |
| Evaluator | MS MARCO TinyBERT-L2-v2 (`tinybert.mci` / FP32) | Scores passage relevance. Separate checks handle response format, length, corrections and objective continuity. Unsupported judgments are explicitly unverified. |
| Generator | Shared Qwen3.5-0.8B instance | Produces email drafts, conversational answers or analysis under the approved objective and mode-specific decoding settings. |

Analyze can match questions to a small offline reference collection. The bundled index contains published short explanations from the NASA Space Place Earth and Universe menus. For a close title match, Qwen selects a source excerpt with constrained decoding and the response links to the source. Other questions use normal generation. Those answers can contain factual errors. The index and URLs are in [spaceplace.json](microcognition/references/spaceplace.json).

## GitHub Pages deployment

Choose **GitHub Actions** in the repository’s Pages settings and run the [Pages workflow](.github/workflows/deploy-pages.yml). Chat, Write emails, Analyze, Create dataset, and Help Me Set Goals run entirely on the visitor’s device. The first visit downloads the 394 MB Qwen3.5-0.8B INT2 checkpoint (or 507 MB Q4_0 on capable desktop WebGPU). Later visits reuse the browser’s model cache when it fits. If the browser runs out of cache space, the worker loads the weights into session memory. The runtime needs writable browser storage and a compatible WebGPU adapter or WebGL 2 with floating-point render targets and an 8192-pixel maximum texture size. Browsers with WebAssembly JavaScript promise integration can run Chat with service workers disabled. Older browsers use the isolated-worker compatibility path.

The browser selects Q4_0 on capable desktop WebGPU adapters and INT2-v2 on mobile, WebGL 2, and constrained GPUs. With INT2-v2, all three models use pruned INT2 weights: Qwen downloads 394,071,824 bytes for generation, POTION 977,537 bytes for embeddings, and TinyBERT 2,701,528 bytes for ranking. The home screen opens once Qwen loads and completes a one-token chat warm-up. Pyodide and the text encoders start in the background. An experimental build (`npm run build:ffn3072`) trims all 24 feed-forward layers to 3,072 channels and reduces Qwen to 375,198,000 bytes. Automatic selection (also `?weights=auto`) prefers the original Q4_0 profile on desktop WebGPU adapters that expose `shader-f16` or `subgroups` and have a maximum buffer size of at least 1 GiB. Use `?weights=int2-v2` to force the packed profile, `?weights=original` for the original Q4/FP32 weights, `?weights=int2-v1` for the earlier 294 MB generator, or `?gpu=webgl` to select WebGL 2 explicitly. [Quality results and reproduction](microcognition/benchmarks/int2/README.md)

The Pages build runs the Python controllers, validation, and FastAPI routes in a Pyodide worker. Browser SQLite stores conversations, goals, and dataset jobs on the site’s origin. The local launcher serves this same bundle at the root path.

## Verification

From `microcognition/frontend` (Node 22 and Python 3):

```bash
npm test
npm run build
npm run test:browser
```

On a WebGL/WebGPU-capable machine, set `MICROCOGNITION_TEST_URL` to the published site or a locally served build and run `node ../scripts/smoke-webgl.mjs` for real inference across all five workspaces. Set `MICROCOGNITION_BROWSER=firefox` to run that check in Firefox.

Checkpoint licenses and source metadata are available in the [Qwen3.5-0.8B GGUF repository](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), [POTION repository](https://huggingface.co/minishlab/potion-base-2M) and [TinyBERT repository](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2). The bundled fonts retain their OFL licenses in the frontend public directory.
