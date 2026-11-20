import { packedWeights, packedVersion } from "./profile";
import type { ModelCall } from "./models";

const base = new URL("./", document.baseURI).href;
type Pending = { resolve: (r: Response) => void; reject: (e: Error) => void; signal: AbortSignal };
const pending = new Map<number, Pending>();
let worker: Worker | undefined;
let nextId = 0;
function progress(message: string) {
  window.dispatchEvent(new CustomEvent("mc-browser-progress", { detail: message }));
}

type ModelMessage = {json: string} & ({port: MessagePort} | {shared: SharedArrayBuffer});

async function modelReply(message: ModelMessage, signal: AbortSignal) {
  let status = 1;
  let result: string;
  try {
    const { infer } = await import("./models");
    signal.throwIfAborted();
    const call: ModelCall = JSON.parse(message.json);
    result = JSON.stringify(await infer(call, signal));
  } catch (error) {
    status = 2;
    result = String(error);
  }
  if ("port" in message) {
    message.port.postMessage({result, status});
    message.port.close();
    return;
  }
  const state = new Int32Array(message.shared, 0, 2);
  const payload = new Uint8Array(message.shared, 8);
  let bytes = new TextEncoder().encode(result);
  if (bytes.length > payload.length) {
    status = 2;
    bytes = new TextEncoder().encode("Model reply exceeds the worker transfer limit.");
  }
  payload.set(bytes);
  state[1] = bytes.length;
  Atomics.store(state, 0, status);
  Atomics.notify(state, 0);
}

function service() {
  if (worker) return worker;
  worker = new Worker(new URL("./service.worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({data}) => {
    const request = pending.get(data.id);
    if (!request) return;
    if (data.type === "model") {
      void modelReply(data, request.signal);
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
  const cancel = globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined"
    ? new Int32Array(new SharedArrayBuffer(4)) : undefined;
  const abort = () => {
    if (cancel) Atomics.store(cancel, 0, 1);
    if (pending.has(id)) active.postMessage({type: "cancel", id});
  };
  request.signal.addEventListener("abort", abort);
  try {
    request.signal.throwIfAborted();
    const body = new Uint8Array(await request.arrayBuffer());
    const needsModel = ["/api/turn", "/api/dataset-recommend"].includes(path)
      || (path.endsWith("/step") && ["generate_batch", "preview"].includes(JSON.parse(new TextDecoder().decode(body)).action));
    if (needsModel) {
      const { loadGenerator } = await import("./models");
      const device = await loadGenerator(request.signal, progress);
      progress("Running on " + device);
    }
    const headers: Record<string, string> = {};
    request.headers.forEach((v, k) => { headers[k] = v; });
    request.signal.throwIfAborted();
    return await new Promise<Response>((resolve, reject) => {
      pending.set(id, {resolve, reject, signal: request.signal});
      active.postMessage({id, base, path, packedWeights, packedVersion, method: request.method, headers, body, cancelled: cancel?.buffer}, [body.buffer]);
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
