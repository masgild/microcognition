import { WebGLLM } from "webgllm";

const model = "unsloth/Qwen3.5-2B-GGUF";
const request = {model, messages: [
  {role: "system", content: "Answer the user's point directly."},
  {role: "user", content: "Write a detailed 1000-word guide to visiting Kyoto in autumn. Describe each day of a seven-day itinerary in full paragraphs, including the journey, food and landscape."}
], temperature: 0.35, seed: 42, max_tokens: 128, reasoning: {effort: "none"}};

let worker, llm, backend;
function command(command, mode) {
  return new Promise((resolve, reject) => {
    const listener = ({data}) => {
      if (!data?.benchmarkReply) return;
      worker.removeEventListener("message", listener);
      if (data.error) reject(Error(data.error));
      else resolve(data.value);
    };
    worker.addEventListener("message", listener);
    worker.postMessage({benchmark: true, command, mode});
  });
}

window.benchmark = {
  request,
  async load(kind) {
    backend = kind;
    worker = new Worker(new URL("./worker.js", import.meta.url), {type: "module"});
    worker.onerror = (event) => console.error("worker", event.message);
    llm = new WebGLLM({worker, webgpu: kind === "webgpu" ? "auto" : false, contextLength: 4096,
      promptCacheBytes: 0, promptCacheDiskBytes: 0});
    let last = "";
    await llm.loadModel(model, {onProgress(p) {
      const progress = p.phase + " " + Math.floor(p.progress * 10) * 10 + "%";
      if (last !== progress) console.log(last = progress);
    }});
  },
  async trial(mode) {
    await llm.resetChat(false, model);
    await command("begin", mode);
    const start = performance.now();
    const completion = await llm.chat.completions.create(request);
    const wallMs = performance.now() - start;
    const metrics = await command("end");
    const {usage, timings, choices} = completion;
    if (metrics.backend !== backend) throw Error("Requested " + backend + " but engine used " + metrics.renderer);
    if (usage.completion_tokens !== 128 || usage.prompt_tokens_details.cached_tokens !== 0) {
      throw Error("Expected 128 generated tokens and a cold prompt: " + JSON.stringify(usage));
    }
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(choices[0].message.content));
    return {mode, ...metrics, wallMs, usage, timings, wallMsPerToken: wallMs / 128,
      decodeMsPerToken: timings.decode_ms / 127, finish: choices[0].finish_reason, text: choices[0].message.content,
      outputHash: Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("")};
  },
  async logits() {
    for (const mode of ["baseline", "fused"]) {
      await llm.resetChat(false, model);
      await command("logits", mode);
      await llm.chat.completions.create(request);
    }
    return await command("logitsDone");
  },
  async close() {
    await llm.unloadModel(model);
    worker.terminate();
  }
};
