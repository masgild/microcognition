import type { ModelCall } from "./models";

const base = new URL("./", document.baseURI).href;
type Pending = { resolve: (r: Response) => void; reject: (e: Error) => void; signal: AbortSignal };
const pending = new Map<number, Pending>();
let worker: Worker | undefined;
let nextId = 0;
function progress(message: string) {
  window.dispatchEvent(new CustomEvent("mc-browser-progress", { detail: message }));
}

async function modelReply(call: ModelCall, shared: SharedArrayBuffer, signal: AbortSignal) {
  const state = new Int32Array(shared, 0, 2);
  const payload = new Uint8Array(shared, 8);
  let status = 1;
  let bytes: Uint8Array;
  try {
    const { infer } = await import("./models");
    bytes = new TextEncoder().encode(JSON.stringify(await infer(call, signal)));
    if (bytes.length > payload.length) throw new Error("Model reply exceeds the worker transfer limit.");
  } catch (error) {
    status = 2;
    bytes = new TextEncoder().encode(String(error)).subarray(0, payload.length);
  }
  payload.set(bytes);
  state[1] = bytes.length;
  Atomics.store(state, 0, status);
  Atomics.notify(state, 0);
}

function service() {
  if (!crossOriginIsolated || typeof SharedArrayBuffer === "undefined")
    throw new Error("The browser workspace needs cross-origin isolation. Allow service workers and reload this page.");
  if (worker) return worker;
  worker = new Worker(new URL("./service.worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({data}) => {
    const request = pending.get(data.id);
    if (!request) return;
    if (data.type === "model") {
      void modelReply(JSON.parse(data.json), data.shared, request.signal);
    } else {
      pending.delete(data.id);
      if (data.type === "error") request.reject(new Error(data.message));
      else request.resolve(new Response(data.text, {status: data.status, headers: {"content-type": "application/json"}}));
    }
  };
  worker.onerror = (event) => {
    for (const request of pending.values()) request.reject(new Error(event.message || "The browser worker stopped."));
    pending.clear();
    worker?.terminate();
    worker = undefined;
  };
  return worker;
}

export async function browserFetch(input: URL | RequestInfo, init?: RequestInit): Promise<Response> {
  const request = new Request(input, init);
  const path = new URL(request.url).pathname;
  const id = ++nextId;
  const active = service();
  const cancel = new Int32Array(new SharedArrayBuffer(4));
  const abort = () => Atomics.store(cancel, 0, 1);
  request.signal.addEventListener("abort", abort);
  try {
    request.signal.throwIfAborted();
    const body = new Uint8Array(await request.arrayBuffer());
    const needsModel = ["/api/turn", "/api/dataset-recommend"].includes(path)
      || (path.endsWith("/step") && ["generate_batch", "preview"].includes(JSON.parse(new TextDecoder().decode(body)).action));
    if (needsModel) {
      const { loadGenerator } = await import("./models");
      await loadGenerator(request.signal, progress);
      progress("Running on WebGL 2");
    }
    const headers: Record<string, string> = {};
    request.headers.forEach((v, k) => { headers[k] = v; });
    return await new Promise<Response>((resolve, reject) => {
      pending.set(id, {resolve, reject, signal: request.signal});
      active.postMessage({id, base, path, method: request.method, headers, body, cancelled: cancel.buffer}, [body.buffer]);
    });
  } finally {
    request.signal.removeEventListener("abort", abort);
    if (request.method !== "GET") progress("");
  }
}

let reminderTimer: number | undefined;
export function startReminderChecks() {
  if (reminderTimer !== undefined) return;
  let checking = false;
  const tick = async () => {
    if (checking || pending.size) return;
    checking = true;
    try { await browserFetch(new URL("/_browser/reminders", location.origin)); }
    catch (error) { console.warn("Browser reminder check failed", error); }
    finally { checking = false; }
  };
  reminderTimer = window.setInterval(tick, 5000);
}
