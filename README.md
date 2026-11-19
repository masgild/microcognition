# MicroCognition

MicroCognition runs Email, Chat and Analyze through a local FastAPI service and a React interface. The three modes share dialogue state. The native service loads three CPU models once per process. The Orchestrator and Generator share one quantized Qwen instance.

## Run the local application

Use Python 3.11, Node.js with npm, and a CPU supported by llama.cpp and ONNX Runtime. The tested configuration is x86-64 Linux with AVX2. Install uv or a Python environment with venv and pip. Building llama-cpp-python from source also needs CMake and a C/C++ toolchain.

```bash
./run.sh
```

Open **http://127.0.0.1:8100/**. First setup installs dependencies and fetches the pinned checkpoints. The model setup verifies each file against its repository metadata and reuses the configured local Q4_K_M GGUF. Inference works offline after setup. A refresh reconnects to the running backend. Set `MICROCOGNITION_PORT` to change the port.

Enter a request in any tab. Switch tabs to use the same history with a different policy. Settings controls CPU threads, deadlines, per-role sampling and attempt limits. Developer inspection shows the selected objective, action decisions, measured timings, actual embedding similarities, relevance scores and generator output. SQLite stores dialogue state in `.cache/conversations.sqlite`. Use **Clear conversation** to delete the current dialogue. The conversation identifier is kept in the browser. Inspection traces are returned for the current run.

## Help Me Set Goals

Open **Help Me Set Goals** on the landing page. Add a goal, record a habit completion, or create an independent task in a daily, weekly, or custom list. Goals show both manual progress and completed subtasks. **Explore Goals** offers 30 editable presets in ten categories. Select an item there to discuss it with Micro, break it into tasks, or propose a priority change. Review each proposed change and choose **Approve** or **Dismiss**. Planning preferences and recent discussion are saved with the workspace.

The goal workspace uses the selected FastAPI backend and its existing SQLite file. Routine edits, completions, and reminder delivery run without inference. Open-ended planning uses the shared Qwen Generator. The browser stores a random access key for each backend address. Returning with the same browser storage and backend restores the workspace. Clearing site storage loses that access key. Remote deployments should use HTTPS and the deployment access controls described below.

### Optional Telegram reminders

Workspace reminders appear under **Reminders → Recent reminders**. To enable Telegram delivery as well:

1. Create a dedicated bot through Telegram’s BotFather. Supply its token as the backend process environment variable `MICROCOGNITION_TELEGRAM_BOT_TOKEN` and restart FastAPI. Keep it out of frontend build variables. Use one running backend worker and a bot with no active webhook or other update poller.
2. Open **Reminders → Connect Telegram**, follow the ten-minute link, and press **Start** in a private chat with the bot. The workspace confirms the connection after the backend receives the update. A new link invalidates the previous token.
3. Add a reminder, choose **telegram**, enter the local time and IANA timezone, select **Enable reminder**, and save. Messages use generic text. Select **Include the item title in Telegram messages** to send the associated title. Disconnecting disables Telegram schedules and cancels queued retries.

The backend checks due reminders every five seconds, including when the browser is closed. It must remain running and have outbound HTTPS access to Telegram. After downtime, the worker can catch up within one hour of a due occurrence. Older occurrences are marked missed. Quiet-hour occurrences and nonexistent spring-forward times are skipped. A repeated fall-back wall time runs once. Failed connections retry with backoff. Rate-limit rejections use Telegram’s retry interval. An interrupted or ambiguous send is recorded as **unknown** and is never automatically resent. The occurrence key combines the workspace, reminder and scheduled local date. [Telegram bot deep links](https://core.telegram.org/bots/features#deep-linking) · [Telegram Bot API](https://core.telegram.org/bots/api)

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

Choose **GitHub Actions** in the repository’s Pages settings and run the [Pages workflow](.github/workflows/deploy-pages.yml). With the backend address empty, Chat, Write emails, Analyze, Create dataset, and Help Me Set Goals run on the visitor’s device. The first generation downloads the 1.21 GB Qwen3.5-2B Q4_0 checkpoint. Later visits reuse the browser’s model cache. The browser needs WebGL 2 with floating-point render targets, an 8192-pixel maximum texture size, service workers, and writable browser storage.

The Pages build runs the existing Python controllers, validation, and FastAPI routes in a Pyodide worker. Qwen generation, POTION embeddings, and TinyBERT ranking use WebGL. Browser SQLite stores conversations, goals, and dataset jobs on the site’s origin. An open tab can process workspace reminders. Telegram delivery and reminders while the site is closed require the native service. Local runs continue to use the native Qwen3-1.7B checkpoint.

To test a Pages build, run `npm run build:pages` and `npm run test:browser` from `microcognition/frontend` using Node 22 and Python 3. On a WebGL-capable machine, set `MICROCOGNITION_TEST_URL` to the published site or a locally served build and run `node ../scripts/smoke-webgl.mjs` for real inference across all five workspaces.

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
