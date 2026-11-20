import { loadGenerator, vocabulary } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  await loadGenerator(signal, report);
  signal.throwIfAborted();
  report("Preparing text models…");
  const { embed, rank } = await import("./encoders");
  // A small pass uploads the encoder tensors and compiles the same GPU kernels used by the tools.
  await Promise.all([vocabulary(), embed("Ready"), rank("Ready", "Ready")]);
}
