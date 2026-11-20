import { WebGLLM, type ChatCompletionMessageParam } from "webgllm";
import { FAST_CHAT_SYSTEM } from "./fastChat";
import Ajv from "ajv";
import { Tokenizer } from "@huggingface/tokenizers";

import { packedProfiles, originalModel, registerPackedModel } from "./modelProfile";
import { packedWeights, packedVersion, preferWebGPU, int2Root } from "./profile";

const model = packedWeights ? packedProfiles[packedVersion].model : originalModel;
const worker = new Worker(new URL("./generator.worker.ts", import.meta.url), { type: "module" });
if (packedWeights) {
  registerPackedModel(int2Root, packedVersion);
  worker.postMessage({ type: "int2-assets", root: int2Root, version: packedVersion });
}
let device = "Browser GPU";
worker.addEventListener("message", ({ data }) => {
  if (data?.type === "ready" && data.backend) device = data.backend;
});
let enginePromise: Promise<WebGLLM> | undefined;
async function getEngine(): Promise<WebGLLM> {
  return enginePromise ??= (async () => {
    let useWebGPU = preferWebGPU;
    let contextLength = 4096;
    if (useWebGPU && typeof navigator !== "undefined" && navigator.gpu) {
      try {
        type Adapter = GPUAdapter & { info?: { isFallbackAdapter?: boolean }; isFallbackAdapter?: boolean };
        const adapter: Adapter | null = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        const fallback = adapter?.info?.isFallbackAdapter === true || adapter?.isFallbackAdapter === true;
        if (!adapter || fallback) {
          useWebGPU = false;
        } else {
          const limits = adapter.limits;
          if (limits.maxBufferSize < 512 * 1024 * 1024 || limits.maxComputeWorkgroupStorageSize < 32768) {
            contextLength = 2048;
          }
        }
      } catch {
        useWebGPU = false;
      }
    } else {
      useWebGPU = false;
    }
    if (!useWebGPU && typeof OffscreenCanvas !== "undefined") {
      try {
        const gl = new OffscreenCanvas(1, 1).getContext("webgl2");
        if (gl && gl.getParameter(gl.MAX_TEXTURE_SIZE) <= 8192) {
          contextLength = 2048;
        }
      } catch { /* Keep default context length. */ }
    }
    return new WebGLLM({ worker, webgpu: useWebGPU ? "auto" : false, contextLength });
  })();
}
let tokenizer: Promise<Tokenizer> | undefined;

function vocabulary() {
  async function file(name: string) {
    const url = "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/" + name;
    let r: Response | undefined;
    if (typeof caches !== "undefined") {
      try {
        const cache = await caches.open("mc-tokenizers-v1");
        r = await cache.match(url);
        if (!r) {
          r = await fetch(url);
          if (r.ok) void cache.put(url, r.clone()).catch(() => undefined);
        }
      } catch { r = undefined; }
    }
    r ??= await fetch(url);
    if (!r.ok) throw new Error("Unable to load the Qwen tokenizer.");
    return r.json();
  }
  return tokenizer ??= Promise.all([file("tokenizer.json"), file("tokenizer_config.json")])
    .then(([tokens, config]) => new Tokenizer(tokens, config))
    .catch(error => { tokenizer = undefined; throw error; });
}

export type ModelCall = {
  op: "devices" | "count" | "rank" | "embed" | "embed_many" | "generate" | "checkPython";
  text: string; texts?: string[]; query: string; passage: string;
  messages: { role: "system" | "assistant" | "user"; content: string }[];
  max_tokens: number; timeout_ms: number; temperature: number; seed: number;
  think: boolean; fastChat?: boolean; actions?: string[]; schema?: Record<string, unknown>;
};

export async function loadGenerator(signal: AbortSignal, progress: (text: string) => void) {
  const engine = await getEngine();
  await engine.loadModel(model, {
    signal, onProgress(p) {
      if (p.phase === "download") {
        const mb = Math.round((p.loadedBytes ?? 0) / 1e6);
        const size = Math.round((packedWeights ? packedProfiles[packedVersion].bytes : 507154688) / 1e6);
        progress(mb ? `Downloading model files · ${mb} MB` : `Loading Qwen · ${size} MB`);
      } else {
        const pct = p.cached
          ? Math.round(Math.max(0, Math.min(1, p.progress)) * 100)
          : Math.round(Math.max(0, Math.min(1, (p.progress - 0.9) / 0.1)) * 100);
        if (pct >= 99) progress("Compiling Qwen shaders…");
        else if (pct > 0) progress(`Preparing Qwen · ${pct}%`);
        else progress("Preparing Qwen…");
      }
    }
  });
  return device;
}

let warmup: Promise<void> | undefined;
let warmupAbort: AbortController | undefined;
export function warmFastChat(signal: AbortSignal) {
  return warmup ??= (async () => {
    const engine = await getEngine();
    signal.throwIfAborted();
    const own = new AbortController();
    warmupAbort = own;
    const stop = () => own.abort();
    signal.addEventListener("abort", stop, { once: true });
    try {
      await engine.chat.completions.create({
        model, messages: [{ role: "system", content: FAST_CHAT_SYSTEM }, { role: "user", content: "." }],
        max_tokens: 1, temperature: 0, reasoning: { effort: "none" },
      }, { signal: own.signal });
    } finally {
      signal.removeEventListener("abort", stop);
      if (warmupAbort === own) warmupAbort = undefined;
    }
  })().catch(() => { warmup = undefined; });
}

export async function infer(call: ModelCall, signal: AbortSignal) {
  if (call.op === "devices") return (await import("./encoders")).encoderDevice();
  if (call.op === "checkPython") return (await import("./codeCheck")).checkPython(call.text, call.timeout_ms, signal);
  if (call.op === "embed") return (await import("./encoders")).embed(call.text);
  if (call.op === "embed_many") return (await import("./encoders")).embedMany(call.texts ?? []);
  if (call.op === "rank") return (await import("./encoders")).rank(call.query, call.passage);
  if (call.op === "count") return (await vocabulary()).encode(call.text).ids.length;

  warmupAbort?.abort();

  await loadGenerator(signal, text => window.dispatchEvent(new CustomEvent("mc-browser-progress", { detail: text })));
  const engine = await getEngine();
  let schema = call.schema;
  const messages: ChatCompletionMessageParam[] = [...call.messages];
  if (call.actions?.length) {
    // References can be long passages. Constrain the index so selection cannot rewrite them.
    messages.push({
      role: "user", content: "Choose the best option. Return its index.\n" +
        call.actions.map((action, index) => index + ". " + action).join("\n")
    });
    schema = {
      type: "object", properties: { index: { enum: call.actions.map((_, i) => i) } },
      required: ["index"], additionalProperties: false
    };
  }
  const controller = new AbortController();
  const stop = () => controller.abort();
  signal.addEventListener("abort", stop, { once: true });
  const timer = setTimeout(stop, call.timeout_ms);
  const start = performance.now();
  try {
    signal.throwIfAborted();
    const isAction = Boolean(call.actions?.length);
    const maxTokens = isAction ? Math.min(call.max_tokens, 16) : call.max_tokens;
    // The Hub checkpoint has no generation_config.json. Carry over the WebGL Qwen sampling defaults.
    const params = {
      top_k: 20, top_p: call.think ? 0.95 : 1, presence_penalty: call.fastChat ? 0 : call.think ? 1.5 : 2,
      min_p: 0, repetition_penalty: 1, model, messages, max_tokens: maxTokens, temperature: call.temperature,
      seed: call.seed, reasoning: call.think ? { effort: "low" as const, max_tokens: Math.min(96, Math.floor(maxTokens / 2)) } : { effort: "none" as const }
    };
    // Validate a direct answer first for complex schemas, but constrain tiny action-index
    // selections immediately so controller calls never waste a full second generation pass.
    if (schema) {
      const fields = schema.properties;
      if (packedWeights && packedVersion === "v2" && messages[0]?.role === "system" &&
        fields && typeof fields === "object" && "answer" in fields && "suggestions" in fields) {
        // Keep the actual planning request last. A second user turn containing only
        // the schema caused the small model to copy schema keywords into proposals.
        const instruction = "Return a JSON object with a short answer, and suggested changes. Here is the schema: " +
          JSON.stringify(schema) + "\nWrite literal values for the user. Do not repeat schema keywords. Output JSON only.";
        messages[0] = { ...messages[0], content: messages[0].content + "\n\n" + instruction };
      } else if (!isAction) {
        messages.push({ role: "user", content: "Return only JSON matching this schema: " + JSON.stringify(schema) });
      }
    }
    let text = "";
    let reasoning = "";
    let promptTokens = 0;
    let completionTokens = 0;
    let firstTokenMs: number | null = null;
    let decodeTps = 0;
    let inferenceMs = 0;
    if (!schema) {
      let pendingFrame = 0;
      let latestText = "";
      const dispatchStream = (detail: string) =>
        window.dispatchEvent(new CustomEvent("mc-browser-stream", { detail }));
      const emitStream = (detail: string) => {
        latestText = detail;
        if (!pendingFrame) {
          pendingFrame = requestAnimationFrame(() => {
            pendingFrame = 0;
            dispatchStream(latestText);
          });
        }
      };
      dispatchStream("");
      try {
        const stream = await engine.chat.completions.create(
          { ...params, stream: true, stream_options: { include_usage: true } },
          { signal: controller.signal },
        );
        for await (const chunk of stream) {
          const delta = chunk.choices[0]?.delta;
          if (delta?.reasoning_content) reasoning += delta.reasoning_content;
          if (delta?.content) {
            text += delta.content;
            emitStream(text);
          }
          if (chunk.usage) {
            promptTokens = chunk.usage.prompt_tokens;
            completionTokens = chunk.usage.completion_tokens;
          }
          if (chunk.timings) {
            firstTokenMs = chunk.timings.first_token_ms;
            decodeTps = chunk.timings.decode_tokens_per_second;
            inferenceMs = chunk.timings.prompt_ms + chunk.timings.decode_ms;
          }
        }
      } finally {
        if (pendingFrame) cancelAnimationFrame(pendingFrame);
        dispatchStream("");
      }
      text = text.trim();
    } else {
      let result = await engine.chat.completions.create(
        isAction
          ? { ...params, response_format: { type: "json_schema", json_schema: { name: "result", schema } } }
          : params,
        { signal: controller.signal },
      );
      text = result.choices[0].message.content?.trim() || "";
      reasoning = result.choices[0].message.reasoning_content || "";
      const validate = new Ajv({ strict: false }).compile(schema);
      const checked = (raw: string) => {
        try {
          const value = JSON.parse(raw.replace(/^```(?:json)?\s*|\s*```$/gi, ""));
          return validate(value) ? JSON.stringify(value) : null;
        } catch { return null; }
      };
      let valid = checked(text);
      if (!valid && !isAction) {
        result = await engine.chat.completions.create({
          ...params,
          response_format: { type: "json_schema", json_schema: { name: "result", schema } }
        },
          { signal: controller.signal });
        valid = checked(result.choices[0].message.content || "");
        reasoning = result.choices[0].message.reasoning_content || "";
      }
      if (!valid) throw new Error("The model did not finish a valid structured reply. Try a shorter request.");
      text = valid;
      promptTokens = result.usage.prompt_tokens;
      completionTokens = result.usage.completion_tokens;
      firstTokenMs = result.timings.first_token_ms;
      decodeTps = result.timings.decode_tokens_per_second;
      inferenceMs = result.timings.prompt_ms + result.timings.decode_ms;
    }
    if (call.actions?.length) {
      const index = JSON.parse(text).index;
      if (!Number.isInteger(index) || !call.actions[index]) throw new Error("Invalid model selection.");
      text = call.actions[index];
    }
    if (call.think && reasoning)
      text = "<think>" + reasoning + "</think>\n" + text;
    return {
      text, model, device, prompt_tokens: promptTokens,
      token_count: completionTokens, ttft_ms: firstTokenMs,
      tokens_per_second: decodeTps, inference_ms: inferenceMs,
      processing_ms: performance.now() - start, generation_wall_ms: performance.now() - start,
      temperature: call.temperature, max_tokens: maxTokens, prompt_truncated: false
    };
  } catch (error) {
    if (controller.signal.aborted) return { stopped: true };
    throw error;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
  }
}
