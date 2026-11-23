import { localProvider } from "../localProvider";
import { detectGpu } from "./gpu";
import { loadGenerator, warmFastChat } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  // 1. Check GPU support (WebGPU -> WebGL 2) before downloading Pyodide, encoders, or Qwen.
  report("Checking GPU support…");
  const gpu = await detectGpu();
  signal.throwIfAborted();

  // 2. Start Pyodide + SQLite and text encoders in the background once GPU support is confirmed.
  void localProvider("").status().catch(() => { /* Workspace tools retry on demand. */ });
  void import("./encoders").then(async encoders => {
    signal.throwIfAborted();
    await encoders.embed("Ready");
    await encoders.rank("Ready", "Ready");
  }).catch(() => undefined);

  // 3. Load Qwen3.5-0.8B INT2-v2 on the detected GPU backend, then warm up chat in the background.
  report(`Using ${gpu.backend} · Loading Qwen…`);
  await loadGenerator(signal, report);
  void warmFastChat(signal).catch(() => undefined);
}
