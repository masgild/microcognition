import { WebGLLM, type ChatCompletionMessageParam } from "webgllm";
import Ajv from "ajv";
import { Tokenizer } from "@huggingface/tokenizers";

import { packedProfiles, originalModel, registerPackedModel } from "./modelProfile";
import { packedWeights, packedVersion, preferWebGPU, int2Root } from "./profile";

const model = packedWeights ? packedProfiles[packedVersion].model : originalModel;
const worker = new Worker(new URL("./generator.worker.ts", import.meta.url), {type: "module"});
if (packedWeights) {
  registerPackedModel(int2Root, packedVersion);
  worker.postMessage({type: "int2-assets", root: int2Root, version: packedVersion});
}
let device = "Browser GPU";
worker.addEventListener("message", ({data}) => {
  if (data?.type === "ready" && data.backend) device = data.backend;
});
const engine = new WebGLLM({worker, webgpu: preferWebGPU ? "auto" : false, contextLength: 4096});
let tokenizer: Promise<Tokenizer> | undefined;

export function vocabulary() {
  async function file(name: string) {
    const r = await fetch("https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/" + name);
    if (!r.ok) throw new Error("Unable to load the Qwen tokenizer.");
    return r.json();
  }
  return tokenizer ??= Promise.all([file("tokenizer.json"), file("tokenizer_config.json")])
    .then(([tokens, config]) => new Tokenizer(tokens, config))
    .catch(error => { tokenizer = undefined; throw error; });
}

export type ModelCall = {
  op: "devices" | "count" | "rank" | "embed" | "generate" | "checkPython";
  text: string; query: string; passage: string;
  messages: {role: "system" | "assistant" | "user"; content: string}[];
  max_tokens: number; timeout_ms: number; temperature: number; seed: number;
  think: boolean; actions?: string[]; schema?: Record<string, unknown>;
};

export async function loadGenerator(signal: AbortSignal, progress: (text: string) => void) {
  await engine.loadModel(model, { signal, onProgress(p) {
    if (p.phase === "download") {
      const mb = Math.round((p.loadedBytes ?? 0) / 1e6);
      const size = Math.round((packedWeights ? packedProfiles[packedVersion].bytes : 507154688) / 1e6);
      progress(mb ? `Downloading model files · ${mb} MB` : `Loading Qwen · ${size} MB`);
    } else progress("Preparing Qwen…");
  } });
  return device;
}

export async function infer(call: ModelCall, signal: AbortSignal) {
  if (call.op === "devices") return (await import("./encoders")).encoderDevice();
  if (call.op === "checkPython") return (await import("./codeCheck")).checkPython(call.text, call.timeout_ms, signal);
  if (call.op === "embed") return (await import("./encoders")).embed(call.text);
  if (call.op === "rank") return (await import("./encoders")).rank(call.query, call.passage);
  if (call.op === "count") return (await vocabulary()).encode(call.text).ids.length;

  await loadGenerator(signal, text => window.dispatchEvent(new CustomEvent("mc-browser-progress", {detail: text})));
  let schema = call.schema;
  const messages: ChatCompletionMessageParam[] = [...call.messages];
  if (call.actions?.length) {
    // References can be long passages. Constrain the index so selection cannot rewrite them.
    messages.push({role: "user", content: "Choose the best option. Return its index.\n" +
      call.actions.map((action, index) => index + ". " + action).join("\n")});
    schema = {type: "object", properties: {index: {enum: call.actions.map((_, i) => i)}},
      required: ["index"], additionalProperties: false};
  }
  const controller = new AbortController();
  const stop = () => controller.abort();
  signal.addEventListener("abort", stop, {once: true});
  const timer = setTimeout(stop, call.timeout_ms);
  const start = performance.now();
  try {
    signal.throwIfAborted();
    // The Hub checkpoint has no generation_config.json. Carry over the WebGL Qwen sampling defaults.
    const params = {top_k: 20, top_p: call.think ? 0.95 : 1, presence_penalty: call.think ? 1.5 : 2,
      min_p: 0, repetition_penalty: 1, model, messages, max_tokens: call.max_tokens, temperature: call.temperature,
      seed: call.seed, reasoning: call.think ? {effort: "low" as const, max_tokens: Math.min(96, Math.floor(call.max_tokens / 2))} : {effort: "none" as const}};
    // Validate a direct answer first. Masking the entire Qwen vocabulary at every
    // token is costly on WebGL, especially for a union of planning schemas.
    if (schema) {
      const fields = schema.properties;
      if (packedWeights && packedVersion === "v2" && messages[0]?.role === "system" &&
          fields && typeof fields === "object" && "answer" in fields && "suggestions" in fields) {
        // Keep the actual planning request last. A second user turn containing only
        // the schema caused the small model to copy schema keywords into proposals.
        const instruction = "Return a JSON object with a short answer, and suggested changes. Here is the schema: " +
          JSON.stringify(schema) + "\nWrite literal values for the user. Do not repeat schema keywords. Output JSON only.";
        messages[0] = {...messages[0], content: messages[0].content + "\n\n" + instruction};
      } else {
        messages.push({role: "user", content: "Return only JSON matching this schema: " + JSON.stringify(schema)});
      }
    }
    let result = await engine.chat.completions.create(params, {signal: controller.signal});
    let text = result.choices[0].message.content?.trim() || "";
    if (schema) {
      const validate = new Ajv({strict: false}).compile(schema);
      const checked = (raw: string) => {
        try {
          const value = JSON.parse(raw.replace(/^```(?:json)?\s*|\s*```$/gi, ""));
          return validate(value) ? JSON.stringify(value) : null;
        } catch { return null; }
      };
      let valid = checked(text);
      if (!valid) {
        result = await engine.chat.completions.create({...params,
          response_format: {type: "json_schema", json_schema: {name: "result", schema}}},
          {signal: controller.signal});
        valid = checked(result.choices[0].message.content || "");
      }
      if (!valid) throw new Error("The model did not finish a valid structured reply. Try a shorter request.");
      text = valid;
    }
    if (call.actions?.length) {
      const index = JSON.parse(text).index;
      if (!Number.isInteger(index) || !call.actions[index]) throw new Error("Invalid model selection.");
      text = call.actions[index];
    }
    if (call.think && result.choices[0].message.reasoning_content)
      text = "<think>" + result.choices[0].message.reasoning_content + "</think>\n" + text;
    const timing = result.timings;
    return {text, model, device, prompt_tokens: result.usage.prompt_tokens,
      token_count: result.usage.completion_tokens, ttft_ms: timing.first_token_ms,
      tokens_per_second: timing.decode_tokens_per_second, inference_ms: timing.prompt_ms + timing.decode_ms,
      processing_ms: performance.now() - start, generation_wall_ms: performance.now() - start,
      temperature: call.temperature, max_tokens: call.max_tokens, prompt_truncated: false};
  } catch (error) {
    if (controller.signal.aborted) return {stopped: true};
    throw error;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
  }
}
