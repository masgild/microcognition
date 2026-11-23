import { Wllama } from "@wllama/wllama";
import Ajv from "ajv";
import { Tokenizer } from "@huggingface/tokenizers";
import { FAST_CHAT_SYSTEM } from "./fastChat";

const model = "bartowski/SmolLM2-360M-Instruct-GGUF";
const modelBytes = 386405280;
const modelDir = "smollm2-360m-instruct";

function isMobileDevice(): boolean {
  if (typeof navigator === "undefined") return false;
  return (
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
    (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1)
  );
}

function cpuThreads(): number {
  const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
  const limit = !isMobileDevice() && cores >= 12 ? Math.min(8, Math.floor(cores / 2)) : 4;
  return Math.max(1, Math.min(limit, cores - 1));
}

let device = "WASM CPU";
let enginePromise: Promise<Wllama> | undefined;
let loadPromise: Promise<string> | undefined;
let warmAbort: AbortController | null = null;
let warmPromise: Promise<void> | null = null;

async function getWllama(): Promise<Wllama> {
  return (enginePromise ??= Promise.resolve().then(() => {
    const wasmUrl = new URL("wasm/wllama.wasm", document.baseURI).href;
    return new Wllama(
      { default: wasmUrl },
      { suppressNativeLog: true, allowOffline: true, parallelDownloads: 1 },
    );
  }));
}

let tokenizer: Promise<Tokenizer> | undefined;

function vocabulary() {
  async function file(name: string) {
    const url = new URL(`${modelDir}/${name}`, document.baseURI).href;
    let r: Response | undefined;
    if (typeof caches !== "undefined") {
      try {
        const cache = await caches.open("mc-tokenizers-v2");
        r = await cache.match(url);
        if (!r) {
          r = await fetch(url);
          if (r.ok) void cache.put(url, r.clone()).catch(() => undefined);
        }
      } catch {
        r = undefined;
      }
    }
    r ??= await fetch(url);
    if (!r.ok) throw new Error("Unable to load the SmolLM2 tokenizer.");
    return r.json();
  }
  return (tokenizer ??= Promise.all([file("tokenizer.json"), file("tokenizer_config.json")])
    .then(([tokens, config]) => new Tokenizer(tokens, config))
    .catch((error) => {
      tokenizer = undefined;
      throw error;
    }));
}

export type ModelCall = {
  op: "devices" | "count" | "rank" | "embed" | "embed_many" | "generate";
  text: string;
  texts?: string[];
  query: string;
  passage: string;
  messages: { role: "system" | "assistant" | "user"; content: string }[];
  max_tokens: number;
  timeout_ms: number;
  temperature: number;
  seed: number;
  fastChat?: boolean;
  actions?: string[];
  schema?: Record<string, unknown>;
};

function isStorageSpaceError(error: unknown): boolean {
  const name = error && typeof error === "object" && "name" in error ? String((error as { name?: unknown }).name) : "";
  const msg = error instanceof Error ? error.message : String(error ?? "");
  return name === "QuotaExceededError" || /no space available|quota|storage|FileSystemSyncAccessHandle/i.test(msg);
}

async function fetchModelBlob(
  url: string,
  signal: AbortSignal,
  progress: (text: string) => void,
): Promise<Blob> {
  const response = await fetch(url, { signal });
  if (!response.ok || !response.body) {
    throw new Error(`Unable to download SmolLM2 model (HTTP ${response.status}).`);
  }
  const totalBytes = Number(response.headers.get("Content-Length") || 0) || modelBytes;
  const totalMb = Math.round(totalBytes / 1e6);
  const reader = response.body.getReader();
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(new Uint8Array(value));
      loaded += value.byteLength;
      progress(`Downloading SmolLM2 · ${Math.round(loaded / 1e6)} / ${totalMb} MB`);
    }
  }
  progress("Initializing SmolLM2 on CPU…");
  return new Blob(chunks, { type: "application/octet-stream" });
}

async function clearLegacyWebGlCache(): Promise<void> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return;
  try {
    const root = await navigator.storage.getDirectory();
    await root.removeEntry("webgl-models", { recursive: true });
  } catch {
    // Directory already absent or OPFS unavailable.
  }
}

// Prior WASM releases downloaded this GGUF under both URLs. Use wllama's cache keys
// so incomplete downloads without URL metadata are removed too.
async function clearRetiredWeights(wllama: Wllama) {
  const url = new URL("int2-v2/qwen.gguf", document.baseURI).href;
  const cache = wllama.cacheManager;
  const keys = await Promise.all([url, url + "?v=wasm-q4-64k"].map(value => cache.getNameFromURL(value)));
  await cache.deleteMany(entry => keys.includes(entry.name) || entry.metadata.originalURL?.split("?")[0] === url);
}

async function clearRetiredTokenizers() {
  if (typeof caches === "undefined") return;
  for (const name of await caches.keys()) {
    if (name !== "mc-tokenizers-v1" && name !== "mc-tokenizers-v2") continue;
    const cache = await caches.open(name);
    for (const file of ["tokenizer.json", "tokenizer_config.json"]) {
      await cache.delete(new URL("int2-v2/" + file, document.baseURI), { ignoreSearch: true });
    }
  }
}

export async function loadGenerator(signal: AbortSignal, progress: (text: string) => void): Promise<string> {
  signal.throwIfAborted();
  if (!loadPromise) {
    loadPromise = (async () => {
      const wllama = await getWllama();
      // Storage may be unavailable in private browsing. In-memory loading still works.
      await Promise.allSettled([clearLegacyWebGlCache(), clearRetiredWeights(wllama), clearRetiredTokenizers()]);
      signal.throwIfAborted();
      if (!wllama.isModelLoaded()) {
        const modelUrl = new URL(`${modelDir}/SmolLM2-360M-Instruct-Q8_0.gguf`, document.baseURI).href;
        const mobile = isMobileDevice();
        const threads = cpuThreads();
        const baseParams = {
          n_ctx: mobile ? 2048 : 4096,
          n_parallel: 1,
          n_gpu_layers: 0,
          n_threads: threads,
          flash_attn: true,
          warmup: false,
        };
        progress(`Loading SmolLM2 on CPU · ${Math.round(modelBytes / 1e6)} MB`);
        try {
          await wllama.loadModelFromUrl(modelUrl, {
            ...baseParams,
            useCache: true,
            signal,
            progressCallback({ loaded, total }: { loaded: number; total: number }) {
              if (signal.aborted) return;
              const totalBytes = total || modelBytes;
              const loadedMb = Math.round(loaded / 1e6);
              const totalMb = Math.round(totalBytes / 1e6);
              if (loaded >= totalBytes && totalBytes > 0) {
                progress("Initializing SmolLM2 on CPU…");
              } else if (loadedMb > 0) {
                progress(`Downloading SmolLM2 · ${loadedMb} / ${totalMb} MB`);
              }
            },
          });
        } catch (error) {
          if (signal.aborted || !isStorageSpaceError(error)) throw error;
          progress("Cache full — loading SmolLM2 in memory…");
          const blob = await fetchModelBlob(modelUrl, signal, progress);
          await wllama.loadModel([blob], baseParams);
        }
        const actualThreads = wllama.getNumThreads();
        device = wllama.isMultithread() && actualThreads > 1 ? `WASM CPU (${actualThreads} threads)` : "WASM CPU";
      }
      return device;
    })().catch((error) => {
      loadPromise = undefined;
      throw error;
    });
  }
  return loadPromise;
}

export function warmFastChat(): void {
  if (warmPromise) return;
  const ctl = new AbortController();
  warmAbort = ctl;
  warmPromise = (async () => {
    try {
      const wllama = await getWllama();
      if (!wllama.isModelLoaded() || ctl.signal.aborted) return;
      await wllama.createChatCompletion({
        messages: [
          { role: "system", content: FAST_CHAT_SYSTEM },
          { role: "user", content: "Hi" },
        ],
        stream: false,
        max_tokens: 1,
        temperature: 0,
        cache_prompt: true,
        abortSignal: ctl.signal,
      });
    } catch {
      // Aborted by a real user turn or optional warm-up failure.
    } finally {
      if (warmAbort === ctl) warmAbort = null;
      warmPromise = null;
    }
  })();
}

export async function infer(call: ModelCall, signal: AbortSignal) {
  if (call.op === "devices") return device;
  if (call.op === "embed") return (await import("./encoders")).embed(call.text);
  if (call.op === "embed_many") return (await import("./encoders")).embedMany(call.texts ?? []);
  if (call.op === "rank") return (await import("./encoders")).rank(call.query, call.passage);
  if (call.op === "count") return (await vocabulary()).encode(call.text).ids.length;

  await loadGenerator(signal, (text) =>
    window.dispatchEvent(new CustomEvent("mc-browser-progress", { detail: text })),
  );
  if (warmAbort) {
    warmAbort.abort();
  }
  if (warmPromise) {
    await warmPromise;
  }
  const wllama = await getWllama();
  let schema = call.schema;
  const messages = call.messages.map((m) => ({ role: m.role, content: m.content }));
  if (call.actions?.length) {
    messages.push({
      role: "user",
      content:
        "Choose the best option. Return its index.\n" +
        call.actions.map((action, index) => `${index}. ${action}`).join("\n"),
    });
    schema = {
      type: "object",
      properties: { index: { enum: call.actions.map((_, i) => i) } },
      required: ["index"],
      additionalProperties: false,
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

    if (schema) {
      const fields = schema.properties;
      if (
        messages[0]?.role === "system" &&
        fields &&
        typeof fields === "object" &&
        "answer" in fields &&
        "suggestions" in fields
      ) {
        const instruction =
          "Return a JSON object with a short answer, and suggested changes. Here is the schema: " +
          JSON.stringify(schema) +
          "\nWrite literal values for the user. Do not repeat schema keywords. Output JSON only.";
        messages[0] = { ...messages[0], content: messages[0].content + "\n\n" + instruction };
      } else if (!isAction) {
        messages.push({
          role: "user",
          content: "Return only JSON matching this schema: " + JSON.stringify(schema),
        });
      }
    }

    const commonParams = {
      messages,
      max_tokens: maxTokens,
      temperature: call.temperature ?? 0.6,
      top_k: 40,
      top_p: 0.9,
      min_p: 0.05,
      penalty_present: call.fastChat ? 0 : 1.0,
      penalty_repeat: call.fastChat ? 1.0 : 1.15,
      seed: call.seed,
      cache_prompt: true,
      abortSignal: controller.signal,
    };

    let text = "";
    let promptTokens = 0;
    let cachedPromptTokens: number | undefined;
    let nativeDecodeTps: number | undefined;
    let completionTokens = 0;
    let firstTokenMs: number | null = null;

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
        const stream = await wllama.createChatCompletion({
          ...commonParams,
          stream: true,
        });
        for await (const chunk of stream) {
          const delta = chunk.choices?.[0]?.delta;
          if (delta?.content) {
            if (firstTokenMs === null) firstTokenMs = performance.now() - start;
            text += delta.content;
            completionTokens++;
            emitStream(text);
          }
          if (chunk.timings) {
            cachedPromptTokens = chunk.timings.cache_n;
            promptTokens = cachedPromptTokens + chunk.timings.prompt_n;
            completionTokens = chunk.timings.predicted_n;
            nativeDecodeTps = chunk.timings.predicted_per_second;
          }
          if (chunk.usage) {
            cachedPromptTokens = chunk.usage.prompt_tokens_details?.cached_tokens ?? cachedPromptTokens;
            promptTokens = chunk.usage.prompt_tokens ?? promptTokens;
            completionTokens = chunk.usage.completion_tokens ?? completionTokens;
          }
        }
      } finally {
        if (pendingFrame) cancelAnimationFrame(pendingFrame);
        dispatchStream("");
      }
      text = text.trim();
    } else {
      let result = await wllama.createChatCompletion({
        ...commonParams,
        stream: false,
        response_format: {
          type: "json_schema",
          json_schema: { name: "result", schema },
        },
      });
      text = result.choices[0]?.message?.content?.trim() || "";
      const validate = new Ajv({ strict: false }).compile(schema);
      const checked = (raw: string) => {
        try {
          const value = JSON.parse(raw.replace(/^```(?:json)?\s*|\s*```$/gi, ""));
          return validate(value) ? JSON.stringify(value) : null;
        } catch {
          return null;
        }
      };
      const valid = checked(text);
      if (!valid) {
        throw new Error("The model did not finish a valid structured reply. Try a shorter request.");
      }
      text = valid;
      promptTokens = result.usage?.prompt_tokens ?? 0;
      cachedPromptTokens = result.usage?.prompt_tokens_details?.cached_tokens;
      completionTokens = result.usage?.completion_tokens ?? 0;
      firstTokenMs = performance.now() - start;
    }

    if (call.actions?.length) {
      const index = JSON.parse(text).index;
      if (!Number.isInteger(index) || !call.actions[index]) {
        throw new Error("Invalid model selection.");
      }
      text = call.actions[index];
    }
    const elapsedMs = performance.now() - start;
    // Structured replies arrive in one piece. Use end-to-end throughput if no decode timing is available.
    const decodeTps = nativeDecodeTps ?? (completionTokens * 1000) / Math.max(1, elapsedMs);

    return {
      text,
      model,
      device,
      prompt_tokens: promptTokens,
      cached_prompt_tokens: cachedPromptTokens,
      token_count: completionTokens,
      ttft_ms: firstTokenMs,
      tokens_per_second: decodeTps,
      inference_ms: elapsedMs,
      processing_ms: elapsedMs,
      generation_wall_ms: elapsedMs,
      temperature: call.temperature,
      max_tokens: maxTokens,
      prompt_truncated: false,
    };
  } catch (error) {
    if (controller.signal.aborted) return { stopped: true };
    throw error;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
  }
}
