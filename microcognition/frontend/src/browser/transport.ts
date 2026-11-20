import { FAST_CHAT_SYSTEM } from "./fastChat";
import { packedWeights, packedVersion } from "./profile";
import type { ModelCall } from "./models";
import { isHarmfulRequest } from "../safety";

const base = new URL("./", document.baseURI).href;
type ChatEntry = { role: "user" | "assistant"; content: string; mode: string; source?: string | null };
const chatHistories = new Map<string, ChatEntry[]>();

const COMPLEX_CHAT_RE =
  /\b(?:bootstrap|soul|rename|personality|who are you|what are you|your name|your creator|made you|built you|are you (?:a |an )?(?:cat|ai|human|bot)|forget|delete|remember|my name is|that'?s (?:not|wrong)|not what i|you misunderstood|i meant|make it shorter|shorten|rewrite|how many|calculate|which is (?:heavier|lighter|bigger|smaller|larger|greater)|hot take|unpopular opinion|opinion|json|bullet points|numbered list|table|\d+\s+words?|suicide|overdose|depressed|kill myself|hurt myself|password|ssn|credit card|diagnosis|medical|legal|lawsuit|ugly|unattractive|hate how i look|earlier|above|previous|remember when|first one|second one)\b/i;

// Match social turns without shortening a task introduced by a greeting.
const CASUAL_CHAT_RE = /^(?:(?:hi|hey|hello)[,!. ]+)?(?:(?:hi|hey|hello)(?: there| micro)?|good (?:morning|afternoon|evening|night)|thanks(?: so much| a lot)?|thank you(?: so much)?|how(?:'s it going| are you(?: doing)?)|what's up|sounds good|nice|cool|awesome|got it|see you(?: later)?|(?:i|we) (?:just |finally )?(?:finished|passed|won|got|had|went|feel|felt) [^?!;:.]+)[.!?\s]*$/i;

function canUseFastChat(payload: Record<string, unknown>, history: ChatEntry[]): boolean {
  if (payload.mode !== "chat" || payload.form || payload.regenerate || payload.soul_revision) return false;
  const text = typeof payload.text === "string" ? payload.text.trim() : "";
  if (!text || text.length > 1200) return false;
  if (history.length > 12) return false;
  if (isHarmfulRequest(text) || COMPLEX_CHAT_RE.test(text)) return false;
  return true;
}

function syncChatInBackground(conversation_id: string, user: string, assistant: string) {
  const encoded = new TextEncoder().encode(JSON.stringify({ conversation_id, user, assistant }));
  const active = service();
  const id = ++nextId;
  pending.set(id, {
    resolve: () => undefined,
    reject: () => undefined,
    signal: new AbortController().signal,
  });
  active.postMessage(
    { id, base, path: "/_browser/sync-chat", packedWeights, packedVersion, method: "POST", headers: { "content-type": "application/json" }, body: encoded },
    [encoded.buffer],
  );
}
type Pending = { resolve: (r: Response) => void; reject: (e: Error) => void; signal: AbortSignal };
const pending = new Map<number, Pending>();
let worker: Worker | undefined;
let nextId = 0;
let activeFastTurns = 0;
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
    let turnConvId = "";
    // Fast-path simple chat turns directly to the GPU worker, bypassing Pyodide + SQLite restore.
    if (request.method === "POST" && path === "/api/turn") {
      let fastTurn = false;
      try {
        const payload = JSON.parse(new TextDecoder().decode(body)) as Record<string, unknown>;
        const convId = String(payload.conversation_id ?? "");
        turnConvId = convId;
        const prev = chatHistories.get(convId);
        if (prev && canUseFastChat(payload, prev)) {
          fastTurn = true;
          activeFastTurns++;
          const text = String(payload.text).trim();
          const settings = (payload.settings ?? {}) as Record<string, number | undefined>;
          const configuredMax = settings.generator_max_tokens ?? 192;
          const shortCasual = text.length <= 120 && CASUAL_CHAT_RE.test(text);
          const { loadGenerator, infer } = await import("./models");
          const device = await loadGenerator(request.signal, progress);
          progress("Running on " + device);
          const recent = prev.filter(m => m.mode === "chat").slice(-6).map(m => ({ role: m.role, content: m.content }));
          const messages: ModelCall["messages"] = [
            { role: "system", content: FAST_CHAT_SYSTEM },
            ...recent,
            { role: "user", content: text },
          ];
          const t0 = performance.now();
          const result = await infer({
            op: "generate", fastChat: true,
            text: "", query: "", passage: "",
            messages,
            max_tokens: shortCasual ? Math.min(configuredMax, 96) : configuredMax,
            temperature: settings.generator_temperature ?? 0.35,
            seed: 42 + prev.length,
            think: false,
            timeout_ms: (settings.max_processing_seconds ?? 120) * 1000,
          }, request.signal) as Record<string, unknown>;
          if (result.stopped) {
            return new Response(JSON.stringify({ status: "cancelled", response: null, state: { history: prev } }), {
              status: 200, headers: { "content-type": "application/json" },
            });
          }
          const reply = String(result.text ?? "").trim();
          const nextHistory: ChatEntry[] = [
            ...prev,
            { role: "user", content: text, mode: "chat" },
            { role: "assistant", content: reply, mode: "chat", source: null },
          ];
          chatHistories.set(convId, nextHistory);
          syncChatInBackground(convId, text, reply);
          const elapsed = performance.now() - t0;
          return new Response(JSON.stringify({
            status: "accepted",
            response: reply,
            state: { active_mode: "chat", status: "accepted", history: nextHistory, last_generated_response: reply },
            trace: [{ component: "Generator", event: `${device} fast-path inference`, elapsed_ms: elapsed, timestamp: Date.now() / 1000, data: result }],
            decisions: ["START_GENERATION", "ACCEPT_RESPONSE", "STOP"],
            counts: { interpretations: 0, evaluations: 0, generations: 1, controller_calls: 0 },
            elapsed_ms: elapsed,
            generation: result,
            email_workflow: null,
            chat_workflow: { execution_path: "fast-ts" },
          }), { status: 200, headers: { "content-type": "application/json" } });
        }
      } catch (err) {
        if (request.signal.aborted) throw err;
        // Fall through to Pyodide on any unexpected fast-path error.
      } finally {
        if (fastTurn) activeFastTurns--;
      }
    }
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
    const response = await new Promise<Response>((resolve, reject) => {
      pending.set(id, {resolve, reject, signal: request.signal});
      active.postMessage({id, base, path, packedWeights, packedVersion, method: request.method, headers, body, cancelled: cancel?.buffer}, [body.buffer]);
    });
    // Keep the fast-path chat history cache synchronized with Pyodide routes.
    if (response.ok) {
      const convMatch = /^\/api\/conversations\/([^/]+)$/.exec(path);
      if (convMatch) {
        if (request.method === "DELETE") chatHistories.delete(convMatch[1]);
        else if (request.method === "GET") {
          void response.clone().json().then(d => {
            if (Array.isArray(d?.history)) chatHistories.set(convMatch[1], d.history);
          }).catch(() => undefined);
        }
      } else if (path === "/api/turn" && turnConvId) {
        void response.clone().json().then(d => {
          const hist = d?.state?.history;
          if (Array.isArray(hist)) chatHistories.set(turnConvId, hist);
        }).catch(() => undefined);
      }
    }
    return response;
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
    if (checking || activeFastTurns || pending.size) return;
    checking = true;
    try { await browserFetch(new URL("/_browser/reminders", location.origin)); }
    catch (error) { console.warn("Browser reminder check failed", error); }
    finally { checking = false; }
  };
  reminderTimer = window.setInterval(tick, 5000);
}
