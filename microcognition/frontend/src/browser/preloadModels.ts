import { localProvider } from "../localProvider";
import { loadGenerator } from "./models";

export default async function preloadModels(signal: AbortSignal, report: (text: string) => void) {
  signal.throwIfAborted();
  report("Loading SmolLM2 on CPU…");
  await Promise.all([localProvider().status(signal), loadGenerator(signal, report)]);
  signal.throwIfAborted();
}
