import { loadGenerator, warmFastChat } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  // Encoder and generator failures can be retried independently on first use.
  void import("./encoders").then(async encoders => {
    signal.throwIfAborted();
    await encoders.embed("Ready");
    await encoders.rank("Ready", "Ready");
  }).catch(() => undefined);
  report("Loading Qwen…");
  await loadGenerator(signal, report);
  report("Warming up chat…");
  await warmFastChat(signal);
}
