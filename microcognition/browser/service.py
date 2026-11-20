"""Run the existing ASGI routes against a browser-owned SQLite database."""
import asyncio
import json
import re
import time
from concurrent.futures import Future
from functools import lru_cache

import anyio.to_thread
import js
from js import model_call, request_cancelled, use_int2
from pyodide.ffi import run_sync

from backend.models.runtime import InferenceStopped, MODEL_CONFIG, ROOT
from backend.goals.reminders import tick

gpu_policy = "WebGPU / WebGL 2"
packed_version = getattr(js, "packed_version", "v1")
quant = "INT2" if use_int2 else "Q4_0"
MODEL_CONFIG["shared"].update(
    checkpoint=f"microcognition/Qwen3.5-0.8B-MCI2-{packed_version}" if use_int2 else "unsloth/Qwen3.5-0.8B-GGUF",
    artifact="qwen.gguf" if use_int2 else "Qwen3.5-0.8B-Q4_0.gguf", backend=gpu_policy)
MODEL_CONFIG["shared"].pop("revision", None)
for role, name in [("interpreter", "potion"), ("evaluator", "tinybert")]:
    MODEL_CONFIG[role].update(artifact=f"{name}.mci" if use_int2 else "model.safetensors", backend=gpu_policy)
# Adapt the packaged default in the virtual filesystem before any profile is read.
soul = ROOT / "configs/SOUL.md"
soul.write_text(soul.read_text().replace("Qwen3-1.7B (Q4_K_M)", f"Qwen3.5-0.8B ({quant})"))
from backend import main
from backend.components import tool_registry


class InlineExecutor:
    """The Python interpreter already runs on a dedicated worker."""

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as error:
            future.set_exception(error)
        return future


async def inline(fn, *args, **options):
    return fn(*args)


# Starlette sync routes and the native app's to_thread calls run on this worker.
asyncio.to_thread = inline
anyio.to_thread.run_sync = inline


def model(op, **args):
    if request_cancelled():
        raise InferenceStopped()
    result = model_call(json.dumps({"op": op, **args}))
    return json.loads(result if isinstance(result, str) else run_sync(result))


class BrowserRuntime:
    def __init__(self):
        self.calls = []
        self.device = gpu_policy

    threads = 1
    potion = True

    def metadata(self):
        return {"ready": True, "device": self.device, "models": MODEL_CONFIG, "load_ms": 0}

    @lru_cache(maxsize=512)
    def embed(self, text):
        return tuple(model("embed", text=text))

    def embed_many(self, texts):
        return [tuple(vec) for vec in model("embed_many", texts=list(texts))]

    def relevance(self, query, passage):
        start = time.perf_counter()
        score = model("rank", query=query, passage=passage)
        return score, (time.perf_counter() - start) * 1000

    def count_tokens(self, text):
        return model("count", text=text)

    def complete(self, prompt, *, temperature, max_tokens, deadline, cancel, threads,
                 on_token=None, seed=42, actions=None, json_schema=None):
        if cancel.is_set() or time.perf_counter() >= deadline:
            raise InferenceStopped()
        messages = [{"role": role, "content": text} for role, text in re.findall(
            r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", prompt, re.S)]
        result = model("generate", messages=messages, temperature=temperature,
                       max_tokens=max_tokens, seed=seed, actions=actions, schema=json_schema,
                       think=prompt.endswith("<think>\n"),
                       timeout_ms=max(1, int((deadline - time.perf_counter()) * 1000)))
        if result.get("stopped") or cancel.is_set() or request_cancelled():
            raise InferenceStopped()
        self.device = result["device"]
        self.calls.append({k: result[k] for k in ("model", "device", "token_count", "prompt_tokens", "inference_ms")})
        if on_token:
            on_token(result["text"])
        return result


def check_python(code, timeout):
    return model("checkPython", text=code, timeout_ms=int(timeout * 1000))


tool_registry.browser_python_check = check_python
runtime = BrowserRuntime()
main.app.state.lock = asyncio.Lock()
main.app.state.goal_bot = None
main.app.state.memory = main.Memory("/workspace.sqlite")


class Controller:
    runtime = runtime

    def __getattr__(self, name):
        controller = main.Orchestrator(runtime, memory=main.app.state.memory)
        controller.pool.shutdown()
        controller.pool = InlineExecutor()
        main.app.state.controller = controller
        return getattr(controller, name)


main.app.state.controller = Controller()


async def _asgi_request(method, path, headers, payload):
    route, _, query = path.partition("?")
    raw_headers = [(k.lower().encode("latin-1"), str(v).encode("latin-1")) for k, v in headers.items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": route,
        "raw_path": route.encode("utf-8"),
        "query_string": query.encode("latin-1"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 0),
        "server": ("browser.local", 80),
    }
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent = True
        return {"type": "http.request", "body": payload, "more_body": False}

    status_code = 500
    chunks = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await main.app(scope, receive, send)
    return status_code, b"".join(chunks).decode("utf-8")


async def dispatch(method, path, headers, body):
    main.app.state.memory.soul_profile.cache_clear()
    tick(main.app.state.memory, None, time.time())
    if path == "/_browser/reminders":
        return json.dumps([200, "{}"])
    if path == "/_browser/sync-chat":
        payload = json.loads(body.to_py().tobytes().decode("utf-8"))
        conv_id = payload["conversation_id"]
        state = main.app.state.memory.load(conv_id)
        state.active_mode = "chat"
        state.status = "accepted"
        state.history.extend([
            {"role": "user", "content": payload["user"], "mode": "chat"},
            {"role": "assistant", "content": payload["assistant"], "mode": "chat", "source": None},
        ])
        state.last_generated_response = payload["assistant"]
        main.app.state.memory.save(conv_id, state)
        return json.dumps([200, "{}"])
    runtime.calls.clear()
    status_code, text = await _asgi_request(method, path, json.loads(headers), body.to_py().tobytes())
    if path == "/api/turn" and 200 <= status_code < 300 and runtime.calls:
        run = json.loads(text)
        run["trace"].append({"component": "Generator", "event": f"{runtime.device} inference",
                             "elapsed_ms": run["elapsed_ms"], "timestamp": time.time(),
                             "data": {"calls": runtime.calls}})
        return json.dumps([status_code, json.dumps(run)])
    return json.dumps([status_code, text])
