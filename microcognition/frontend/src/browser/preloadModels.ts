import { localProvider } from "../localProvider";
import { loadGenerator } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  // Start Pyodide + SQLite and CPU text encoders in the background.
  void localProvider("").status().catch(() => { /* Workspace tools retry on demand. */ });
  void import("./encoders").then(async encoders => {
    signal.throwIfAborted();
    await encoders.embed("Ready");
    await encoders.rank("Ready", "Ready");
  }).catch(() => undefined);

  // Load Qwen3.5-0.8B Q4_0 on pure WASM CPU.
  report("Loading Qwen on CPU…");
  await loadGenerator(signal, report);
}
