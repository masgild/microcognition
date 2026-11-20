import { loadGenerator, vocabulary } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  // Overlap tokenizer + pure-JS POTION embeddings with Qwen GPU load/compilation.
  const vocabPromise = vocabulary();
  const potionPromise = import("./encoders").then(async (mod) => {
    await mod.embed("Ready");
    return mod;
  });
  await loadGenerator(signal, report);
  signal.throwIfAborted();
  report("Preparing text models…");
  const [, encoders] = await Promise.all([vocabPromise, potionPromise]);
  // Warm TinyBERT + TF.js in the background after the workspace unlocks.
  void encoders.rank("Ready", "Ready").catch(() => undefined);
}
