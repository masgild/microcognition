import { localProvider } from "../localProvider";
import { loadGenerator, warmFastChat } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  // Start Pyodide + SQLite and CPU text encoders in the background.
  void localProvider("").status().catch(() => { /* Workspace tools retry on demand. */ });
  void import("./encoders").then(async encoders => {
    signal.throwIfAborted();
    await encoders.embed("Ready");
    await encoders.rank("Ready", "Ready");
  }).catch(() => undefined);

  // Load SmolLM2-360M-Instruct Q4_0 on pure WASM CPU, then warm the system prompt prefix in the background.
  report("Loading SmolLM2 on CPU…");
  await loadGenerator(signal, report);
  signal.throwIfAborted();
  // The gate releases its startup signal when ready. A real turn cancels the warm-up.
  warmFastChat();
}
