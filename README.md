# MicroCognition

MicroCognition runs Email, Chat and Analyze through a local FastAPI service and a React interface. The three modes share dialogue state. The native service loads three CPU models once per process. The Orchestrator and Generator share one quantized Qwen instance.

## Run the local application

Use Python 3.11, Node.js with npm, and a CPU supported by llama.cpp and ONNX Runtime. The tested configuration is x86-64 Linux with AVX2. Install uv or a Python environment with venv and pip. Building llama-cpp-python from source also needs CMake and a C/C++ toolchain.

```bash
./run.sh
```

Open **http://127.0.0.1:8100/**. First setup installs dependencies and fetches the pinned checkpoints. The model setup verifies each file against its repository metadata and reuses the project's existing 491 MB Q4_K_M GGUF. Inference works offline after setup. A refresh reconnects to the running backend. Set `MICROCOGNITION_PORT` to change the port.

Enter a request in any tab. Switch tabs to use the same history with a different policy. Settings controls CPU threads, deadlines, per-role sampling and attempt limits. Developer inspection shows the selected objective, action decisions, measured timings, actual embedding similarities, relevance scores and generator output. SQLite stores dialogue state in `.cache/conversations.sqlite`. Use **Clear conversation** to delete the current dialogue. The conversation identifier is kept in the browser. Inspection traces are returned for the current run.

## Architecture

| Role | Model | Responsibility |
|---|---|---|
| Orchestrator | Qwen2.5-0.5B-Instruct Q4_K_M | Maintains the objective, chooses among grammar-constrained actions and approves or requests revision. The controller applies deterministic budgets, correction handling and fast paths. |
| Interpreter | POTION-base-2M | Embeds the original input and compares it with intent prototypes. Dialogue rules identify clarifications, revisions and corrections. The trace labels the learned similarities and heuristic matches. |
| Evaluator | MS MARCO TinyBERT-L2-v2, UINT8 ONNX | Scores passage relevance. Separate checks handle response format, length, corrections and objective continuity. Unsupported judgments are explicitly unverified. |
| Generator | Shared Qwen instance | Produces email drafts, conversational answers or analysis under the approved objective and mode-specific decoding settings. |

The interpreter starts on its own worker as the controller opens the objective. Greetings and topic clarification can skip controller inference and ranking. More involved turns may request reinterpretation, relevance assessment and revision. The native runtime serializes calls on the shared weights. The service commits only accepted responses and clarification turns. Cancellation and exhaustion leave the previous saved dialogue available for retry.

The 4,096-token native context uses a bounded window of history. Long prompts can lose middle tokens. The generator trace reports `prompt_truncated`. Mode defaults and checkpoint revisions are under [configs](microcognition/configs). `GET /api/status` reports the active files, parameter counts and actual load time.

Analyze can match questions to a small offline reference collection. The bundled index contains published short explanations from the NASA Space Place Earth and Universe menus. For a close title match, Qwen selects a source excerpt with constrained decoding and the response links to the source. Other questions use normal generation. Those answers can contain factual errors. The index and URLs are in [spaceplace.json](microcognition/references/spaceplace.json). To refresh it, run `microcognition/scripts/import_spaceplace.py` with requests and Beautiful Soup installed.

## Run the same app on GitHub Pages

Localhost and GitHub Pages use the same React entry point and the same four-role FastAPI service. The browser sends turns to the selected service. That machine runs the models and stores the conversation. Local runs use the API at the page’s own origin.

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

Frontend checks run from `microcognition/frontend` using `npm test`, `npm run build`, and `npm run test:browser`. Run `npm run test:local` against the running service on port 8100 for the real CPU inference UI check.

## Recovery

The original checkout contained the React tools, browser inference runtime, benchmark fixtures and the Qwen checkpoint. Its Python components and model configuration were absent, and the directory had no Git history. IDE snapshots recovered the native inference implementation, evaluator checks, embedding taxonomy and old configuration. The old generator configuration targeted Supra, and the archived components referenced missing modules and schema fields. The reconstruction reuses the compatible runtime and checks and supplies the controller, mode policies, dialogue persistence and provider integration for Qwen. The archived snapshots are preserved under `.cache/recovered`.

Checkpoint licenses and source metadata are available in the [Qwen GGUF repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), [POTION repository](https://huggingface.co/minishlab/potion-base-2M) and [TinyBERT repository](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2). The bundled fonts retain their OFL licenses in the frontend public directory.
