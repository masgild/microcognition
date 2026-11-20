// Pyodide can suspend a synchronous Python call until a JavaScript promise settles.
export const canSuspendPython = typeof Reflect.get(WebAssembly, "Suspending") === "function"
  && typeof Reflect.get(WebAssembly, "promising") === "function";

export function requireInferenceBridge() {
  if (!canSuspendPython && (!globalThis.crossOriginIsolated || typeof SharedArrayBuffer === "undefined")) {
    throw new Error("On-device inference needs WebAssembly promise integration or an isolated tab in this browser. Open the app directly in a current browser.");
  }
}
