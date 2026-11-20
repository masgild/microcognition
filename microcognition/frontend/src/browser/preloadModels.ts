import { loadGenerator, vocabulary } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  // Overlap tokenizer fetch and encoder module import with Qwen GPU load/compilation.
  const vocabPromise = vocabulary();
  const encodersPromise = import("./encoders");
  await loadGenerator(signal, report);
  signal.throwIfAborted();
  report("Preparing text models…");
  const { embed, rank } = await encodersPromise;
  // A small pass uploads the encoder tensors and compiles the same GPU kernels used by the tools.
  await Promise.all([vocabPromise, embed("Ready"), rank("Ready", "Ready")]);
}
