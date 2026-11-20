// Pyodide can suspend a synchronous Python call until a JavaScript promise settles.
export const canSuspendPython = typeof Reflect.get(WebAssembly, "Suspending") === "function"
  && typeof Reflect.get(WebAssembly, "promising") === "function";
