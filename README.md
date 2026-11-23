# MicroCognition

MicroCognition runs Chat, Write emails, Analyze, Create dataset and Help Me Set Goals in a browser. Localhost and GitHub Pages serve the same static build. Both run the Python workflows and SQLite in a worker and perform inference on the device using WebGPU where available, with WebGL 2 as the fallback.

## Run the local application

Use Node.js 22 with npm and Python 3. From the repository root run:

```bash
./run.sh
```

Open **http://127.0.0.1:8100/**. The script installs frontend dependencies if needed, builds the same artifact as Pages, and serves it on localhost. Set `MICROCOGNITION_PORT` to change the port. The first visit downloads the packed Qwen3.5-0.8B INT2 weights (394 MB). Each origin has its own model cache and SQLite workspace. Developer inspection shows the model, device and measured timings for a turn.

The optional CPU service remains available with `./run.sh --native`. It uses Python 3.11, llama.cpp and ONNX Runtime. Its first setup fetches the pinned native checkpoints and may require CMake and a C/C++ toolchain. To use its existing `.cache/conversations.sqlite` database, enter the service URL in **Settings → Inference backend**.

## Help Me Set Goals

Open **Help Me Set Goals** on the landing page. Add a goal, record a habit completion, or create an independent task in a daily, weekly, or custom list. Goals show both manual progress and completed subtasks. **Explore Goals** offers 30 editable presets in ten categories. Select an item there to discuss it with Micro, break it into tasks, or propose a priority change. Review each proposed change and choose **Approve** or **Dismiss**. Planning preferences and recent discussion are saved with the workspace.

The goal workspace uses the selected FastAPI backend and its existing SQLite file. Routine edits, completions, and reminder delivery run without inference. Open-ended planning uses the shared Qwen Generator. The browser stores a random access key for each backend address. Returning with the same browser storage and backend restores the workspace. Clearing site storage loses that access key. Remote deployments should use HTTPS and the deployment access controls described below.

### Optional Telegram reminders

Workspace reminders appear under **Reminders → Recent reminders**. To enable Telegram delivery as well:

1. Create a dedicated bot through Telegram’s BotFather. Supply its token as the backend process environment variable `MICROCOGNITION_TELEGRAM_BOT_TOKEN` and restart FastAPI. Keep it out of frontend build variables. Use one running backend worker and a bot with no active webhook or other update poller.
2. Open **Reminders → Connect Telegram**, follow the ten-minute link, and press **Start** in a private chat with the bot. The workspace confirms the connection after the backend receives the update. A new link invalidates the previous token.
3. Add a reminder, choose **telegram**, enter the local time and IANA timezone, select **Enable reminder**, and save. Messages use generic text. Select **Include the item title in Telegram messages** to send the associated title. Disconnecting disables Telegram schedules and cancels queued retries.

The optional native backend checks due reminders every five seconds, including when the browser is closed. The browser workspace checks reminders while its tab is open. It must remain running and have outbound HTTPS access to Telegram. After downtime, the worker can catch up within one hour of a due occurrence. Older occurrences are marked missed. Quiet-hour occurrences and nonexistent spring-forward times are skipped. A repeated fall-back wall time runs once. Failed connections retry with backoff. Rate-limit rejections use Telegram’s retry interval. An interrupted or ambiguous send is recorded as **unknown** and is never automatically resent. The occurrence key combines the workspace, reminder and scheduled local date. [Telegram bot deep links](https://core.telegram.org/bots/features#deep-linking) · [Telegram Bot API](https://core.telegram.org/bots/api)

Run the goal integration tests from the repository root with `PYTHONPATH=microcognition .cache/backend-env/bin/python -m unittest -v tests.test_goals`. With a built test backend running, `node microcognition/scripts/smoke-goals.mjs` exercises the interface in an isolated browser profile. Set `MICROCOGNITION_TEST_URL` to test another backend address.

## Personalize Micro in Chat

Micro is a cat. The default voice is curious, observant and dry, with room for a straight answer when a joke would get in the way. Open Chat and try **“Be less sarcastic and keep your replies short.”** Micro shows the complete proposed SOUL. Reply **“approve”** to use it, describe an edit, or say **“cancel”**. A one-turn instruction such as “Be formal for this reply” applies to that reply.

For a guided setup, say **“Customize your personality.”** Micro asks about communication, relationship, personality and boundaries. You can supply several preferences together, skip a question, or say **“draft now”** at any point. **“Reset your personality”** previews the bundled default for approval. The setup recognizes English phrasing for supported preferences, including reply language, name, role, humor, tone and corrections. The cat identity carries through name and voice changes.

The browser keeps one conversation ID per origin. Approval saves the Markdown SOUL under that ID on the selected backend. Clearing the conversation removes its history and unfinished draft and keeps its approved SOUL for the next chat. Other browser IDs start with their own default. [Default SOUL](microcognition/configs/SOUL.md)

### How a turn uses the SOUL

Ordinary Chat uses the existing Interpreter and thread manager. The scheduler retrieves the cached SOUL, gathers relevant conversation context, and sends both to the shared Qwen Generator in separate message roles. Safety checks take priority over voice preferences. Distress calls for a calm, practical reply. Simple turns use one Qwen generation and skip controller inference and TinyBERT ranking.

The bootstrap skill loads on a direct customization request or a reply to an active setup. Its four-phase conversation and bounded style rules are executable Python. Questions, previews, edits and approvals need no model calls. Only a direct approval of the displayed draft activates its rules. The browser sends the revision it saw to detect stale approvals across tabs. [Bootstrap implementation](microcognition/backend/components/bootstrap_soul.py) · [DeerFlow bootstrap reference](https://github.com/bytedance/deer-flow/tree/main/skills/public/bootstrap)

SQLite keeps three distinct records. The profile holds the approved Markdown and pending draft. Conversation memory holds topics and facts. The chat ledger records the latest operation and resource use. Approval commits the profile, visible exchange and ledger together. Bootstrap exchanges remain visible in Chat and are excluded from Qwen dialogue history, compaction and topic retrieval. Retrieved material has no path to the profile writer.

## Architecture

| Role | Model | Responsibility |
|---|---|---|
| Orchestrator | Qwen3-1.7B Q4_K_M | Maintains the objective, chooses among grammar-constrained actions and approves or requests revision. The controller applies deterministic budgets, correction handling and fast paths. |
| Interpreter | POTION-base-2M | Embeds the original input and compares it with intent prototypes. Dialogue rules identify clarifications, revisions and corrections. The trace labels the learned similarities and heuristic matches. |
| Evaluator | MS MARCO TinyBERT-L2-v2, UINT8 ONNX | Scores passage relevance. Separate checks handle response format, length, corrections and objective continuity. Unsupported judgments are explicitly unverified. |
| Generator | Shared Qwen instance | Produces email drafts, conversational answers or analysis under the approved objective and mode-specific decoding settings. |

The interpreter starts on its own worker as the controller opens the objective. Greetings and topic clarification can skip controller inference and ranking. More involved turns may request reinterpretation, relevance assessment and revision. The native runtime serializes calls on the shared weights. The service commits only accepted responses and clarification turns. Cancellation and exhaustion leave the previous saved dialogue available for retry.

The 4,096-token native context uses a bounded window of history. Long prompts can lose middle tokens. The generator trace reports `prompt_truncated`. Mode defaults and checkpoint revisions are under [configs](microcognition/configs). `GET /api/status` reports the active files, parameter counts and actual load time.

Analyze can match questions to a small offline reference collection. The bundled index contains published short explanations from the NASA Space Place Earth and Universe menus. For a close title match, Qwen selects a source excerpt with constrained decoding and the response links to the source. Other questions use normal generation. Those answers can contain factual errors. The index and URLs are in [spaceplace.json](microcognition/references/spaceplace.json). To refresh it, run `microcognition/scripts/import_spaceplace.py` with requests and Beautiful Soup installed.

## Run the same app on GitHub Pages

Choose **GitHub Actions** in the repository’s Pages settings and run the [Pages workflow](.github/workflows/deploy-pages.yml). With the backend address empty, Chat, Write emails, Analyze, Create dataset, and Help Me Set Goals run on the visitor’s device. The first visit downloads the 394 MB Qwen3.5-0.8B INT2 checkpoint. Later visits reuse the browser’s model cache when it fits. If the browser runs out of cache space, the worker loads the weights into session memory. Chat can continue on the GPU, and reopening the app may download the weights again. The runtime needs writable browser storage and a compatible WebGPU adapter or WebGL 2 with floating-point render targets and an 8192-pixel maximum texture size. Browsers with WebAssembly JavaScript promise integration can run Chat with service workers disabled. Older browsers use the isolated-worker compatibility path.

The browser selects native Q4_0 on capable desktop WebGPU adapters and INT2-v2 on mobile, WebGL 2, and constrained GPUs. With INT2-v2, all three models use pruned INT2 weights. Qwen downloads 394,071,824 bytes for generation, POTION 977,537 bytes for embeddings, and TinyBERT 2,701,528 bytes for ranking. The home screen opens once Qwen loads and completes a one-token chat warm-up. Pyodide and the text encoders start in the background. The default pack uses four storage bits per weight before codebooks and headers. An experimental build (`npm run build:ffn3072`) trims all 24 feed-forward layers to 3,072 channels and reduces Qwen to 375,198,000 bytes. It runs faster in the Intel WebGPU benchmark but loses arithmetic and instruction accuracy. Automatic selection (also `?weights=auto`) prefers the original Q4_0 profile on desktop WebGPU adapters that expose shader-f16 or subgroups and have a maximum buffer size of at least 1 GiB. This profile downloads about 113 MB more generator weights when selected. Use `?weights=int2-v2` to force the packed profile, `?weights=original` for the original Q4/FP32 weights, `?weights=int2-v1` for the earlier 294 MB generator, or `?gpu=webgl` to select WebGL 2 explicitly. [Quality results and reproduction](microcognition/benchmarks/int2/README.md)

The Pages build runs the existing Python controllers, validation, and FastAPI routes in a Pyodide worker. Qwen generation, POTION embeddings, and TinyBERT ranking select WebGPU first and fall back to WebGL 2. Browser SQLite stores conversations, goals, and dataset jobs on the site’s origin. An open tab can process workspace reminders. Telegram delivery and reminders while the site is closed require the native service. The local launcher serves this same bundle at the root path.

To test a Pages build, run `npm run build:pages` and `npm run test:browser` from `microcognition/frontend` using Node 22 and Python 3. On a WebGL-capable machine, set `MICROCOGNITION_TEST_URL` to the published site or a locally served build and run `node ../scripts/smoke-webgl.mjs` for real inference across all five workspaces. Set `MICROCOGNITION_BROWSER=firefox` to run that check in Firefox.

### Connect the optional native inference service

1. Run the MicroCognition service on a machine reachable by your visitors. Expose it through an HTTPS reverse proxy, using one backend worker to share the models. Configure access control appropriate for your audience.
2. Set `MICROCOGNITION_ORIGINS=https://OWNER.github.io` in the backend process environment before startup. Use the actual frontend origin, including any custom domain, without the repository path.
3. In GitHub repository Settings → Secrets and variables → Actions → Variables, set `MICROCOGNITION_BACKEND_URL` to the HTTPS service address. A path prefix is supported when the reverse proxy forwards it to the backend.
4. In Settings → Pages, choose **GitHub Actions**. Run the [Pages workflow](.github/workflows/deploy-pages.yml) or push to the configured deployment branch. Open the published site and look for **Models ready**.

The deployment variable connects visitors automatically. A visitor can also enter the service address under **Settings → Inference backend**. After connecting, Write emails, Chat, Analyze and Developer inspection work through the same endpoint. Existing native conversation IDs are reused on their original browser origin. Earlier browser-only transcripts are available under **Saved browser chats** on the origin where they were saved.

## Verification and experiments

With the native service running:

```bash
.cache/backend-env/bin/python microcognition/tests/scenarios.py
node microcognition/scripts/smoke-architecture.mjs
```

The live scenarios cover greeting cost, clarification, opinion continuity, correction, editing the previous email, analytical explanation, mode switching, persistence and deletion. The Playwright check uses the visible interface. Install Chromium via Playwright or set `CHROMIUM_PATH` to an installed Chromium executable.

Run the four ablations and optional precision comparison:

```bash
microcognition/scripts/setup_local.sh --reference
.cache/backend-env/bin/python microcognition/benchmarks/architecture.py --reference
```

The reference comparison fetches the official FP16 GGUF as a separate benchmark artifact. Normal startup uses Q4_K_M. The benchmark runs each variant in a fresh process, records model load time, per-role times, call counts, total latency and peak RSS, and writes the responses and checks to `.cache/architecture-benchmark.json`. See [measured results](microcognition/benchmarks/RESULTS.md) for the tested scope.

Run the Bootstrap Soul API regressions from the repository root:

```bash
PYTHONPATH=microcognition .cache/backend-env/bin/python -m unittest -v tests.test_bootstrap_soul
```

The native scenario uses a temporary database and the existing checkpoints. It prints replies for review across casual chat, troubleshooting, disagreement, brainstorming, distress, topic return and a personalized French identity check. The resource-only option runs two fixed prompts at four CPU threads and a 64-token output limit.

```bash
PYTHONPATH=microcognition .cache/backend-env/bin/python microcognition/tests/soul_scenarios.py
PYTHONPATH=microcognition .cache/backend-env/bin/python microcognition/tests/soul_scenarios.py --resources-only
```

On the local Qwen3-1.7B Q4_K_M checkpoint, the same two isolated turns produced these single-run measurements against the pre-SOUL revision `5d0c3bd`. Both versions made one Generator call and zero controller or evaluator calls per turn.

| Input | Prompt tokens before → after | Output tokens before → after | Scheduler latency before → after |
|---|---:|---:|---:|
| Hello! | 129 → 267 | 9 → 24 | 1.11 s → 2.74 s |
| My model keeps repeating itself. | 133 → 271 | 64 → 64 | 2.66 s → 2.71 s |

Peak process RSS after the second turn was 2,344 MiB before and 2,363 MiB after. Timings and RSS vary with the host and generated answer length. These two turns measure the default prompt overhead. The interaction scenarios print the actual text for human judgment of voice and humor.

Frontend checks run from `microcognition/frontend` using `npm test`, `npm run build`, and `npm run test:browser`. Run `npm run test:local` against the running service on port 8100 for the real CPU inference UI check.

## Recovery

The original checkout contained the React tools, browser inference runtime, benchmark fixtures and the Qwen checkpoint. Its Python components and model configuration were absent, and the directory had no Git history. IDE snapshots recovered the native inference implementation, evaluator checks, embedding taxonomy and old configuration. The old generator configuration targeted Supra, and the archived components referenced missing modules and schema fields. The reconstruction reuses the compatible runtime and checks and supplies the controller, mode policies, dialogue persistence and provider integration for Qwen. The archived snapshots are preserved under `.cache/recovered`.

Checkpoint licenses and source metadata are available in the [Qwen GGUF repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), [POTION repository](https://huggingface.co/minishlab/potion-base-2M) and [TinyBERT repository](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2). The bundled fonts retain their OFL licenses in the frontend public directory.
