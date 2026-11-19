import type { Length, Mode } from "./workspace";

export type GenerationOptions = { task?: Mode; length?: Length };

// Keep the full context and original GGUF/KV precision. No smaller model,
// reduced context, speculative approximation, or shortened replies for speed.
export function runtimeParams(isolated: boolean, cores: number) {
  return {
    n_ctx: 4096,
    n_threads: isolated ? Math.max(1, Math.min(8, Math.floor((cores || 2) / 2))) : 1,
    n_gpu_layers: 0,
    n_batch: 128,
    n_ubatch: 128,
    n_parallel: 1,
  };
}

export function generationParams({ task = "chat", length = "Medium" }: GenerationOptions = {}) {
  return {
    // At least the former 384-token allowance; detailed work gets more room.
    max_tokens: task === "chat" || length === "Detailed" ? 768 : length === "Medium" ? 512 : 384,
    temperature: task === "analyze" ? 0 : task === "email" ? 0.3 : 0.7,
    top_p: 0.9,
    // Extraction must be able to repeat exact names and figures from the source.
    penalty_repeat: task === "analyze" ? 1 : 1.1,
    cache_prompt: true,
  };
}
