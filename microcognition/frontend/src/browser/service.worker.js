import { canSuspendPython, requireInferenceBridge } from "./bridge";

// The web lock covers restore, execution and commit across every tab on this site.
let python;
let database;
let lastDbStamp = "";
let sharedBridge;
let pypdfReady = false;
let cancellation;
let activeId;
// Tracks cancellation even while a request is waiting for another tab's lock.
const requests = new Map();
const decoder = new TextDecoder();

self.request_cancelled = () => requests.get(activeId) === true || (!!cancellation && !!Atomics.load(cancellation, 0));
self.model_call = (json) => {
  if (self.request_cancelled()) throw new Error("Stopped.");
  if (canSuspendPython) {
    const { port1, port2 } = new MessageChannel();
    return new Promise((resolve, reject) => {
      port1.onmessage = ({ data }) => {
        port1.close();
        if (data.status === 2) reject(new Error(data.result));
        else resolve(data.result);
      };
      self.postMessage({ type: "model", id: activeId, json, port: port2 }, [port2]);
    });
  }
  requireInferenceBridge();
  sharedBridge ??= new SharedArrayBuffer(8 + 1024 * 1024);
  const state = new Int32Array(sharedBridge, 0, 2);
  state[0] = 0;
  state[1] = 0;
  self.postMessage({ type: "model", id: activeId, json, shared: sharedBridge });
  Atomics.wait(state, 0, 0);
  const result = decoder.decode(new Uint8Array(sharedBridge, 8, state[1]).slice());
  if (state[0] === 2) throw new Error(result);
  return result;
};

async function initialize(base) {
  const indexURL = new URL("browser/", base).href;
  const { loadPyodide } = await import(/* @vite-ignore */ indexURL + "pyodide.mjs");
  const py = await loadPyodide({ indexURL });
  await py.loadPackage(["fastapi", "numpy", "pyyaml", "sqlite3", "tzdata"]);
  // Unpack only the core app archive at startup; pypdf.whl unpacks lazily on first PDF/dataset call.
  const response = await fetch(indexURL + "app.zip", { cache: "no-cache" });
  if (!response.ok) throw new Error(`Unable to load app.zip (HTTP ${response.status}).`);
  py.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: "/app" });
  const root = await navigator.storage.getDirectory();
  const folder = await root.getDirectoryHandle(encodeURIComponent(new URL(base).pathname), { create: true });
  database = await folder.getFileHandle("workspace.sqlite", { create: true });
  await restore(py);
  await py.runPythonAsync("import sys\nsys.path.insert(0, '/app')\nfrom browser.service import dispatch");
  return py;
}

async function restore(py) {
  const snapshot = await database.getFile();
  if (!snapshot.size) return;
  const stamp = `${snapshot.size}:${snapshot.lastModified}`;
  if (stamp === lastDbStamp) return;
  py.FS.writeFile("/workspace.sqlite", new Uint8Array(await snapshot.arrayBuffer()));
  lastDbStamp = stamp;
}

async function handle({ id, base, packedWeights, packedVersion, method, path, headers, body, cancelled }) {
  cancellation = cancelled ? new Int32Array(cancelled) : undefined;
  activeId = id;
  if (self.request_cancelled()) throw new Error("Stopped.");
  self.packed_version = packedVersion;
  self.use_int2 = packedWeights === true;
  if (!python) python = await initialize(base);
  else await restore(python);
  if (!pypdfReady && (path.startsWith("/api/extract-pdf") || path.startsWith("/api/dataset"))) {
    const response = await fetch(new URL("browser/pypdf.whl", base).href);
    if (!response.ok) throw new Error(`Unable to load pypdf.whl (HTTP ${response.status}).`);
    python.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: "/app" });
    pypdfReady = true;
  }
  // SQLite increments the header change counter after a committed write.
  const changeCounter = () => {
    const file = python.FS.open("/workspace.sqlite", "r");
    const header = new Uint8Array(4);
    try { python.FS.read(file, header, 0, 4, 24); }
    finally { python.FS.close(file); }
    return new DataView(header.buffer).getUint32(0);
  };
  const before = changeCounter();
  const needsInitialSave = !(await database.getFile()).size;
  const dispatch = python.globals.get("dispatch");
  try {
    const result = await dispatch(method, path, JSON.stringify(headers), body);
    const [status, text] = JSON.parse(result);
    // Even a GET can enqueue a due workspace reminder.
    if (self.request_cancelled()) throw new Error("Stopped.");
    if (needsInitialSave || before !== changeCounter()) {
      const stream = await database.createWritable();
      await stream.write(python.FS.readFile("/workspace.sqlite"));
      await stream.close();
      const saved = await database.getFile();
      lastDbStamp = `${saved.size}:${saved.lastModified}`;
    }
    self.postMessage({ type: "response", id, status, text });
  } finally {
    dispatch.destroy();
  }
}

self.onmessage = ({ data }) => {
  if (data.type === "cancel") {
    if (requests.has(data.id)) requests.set(data.id, true);
    return;
  }
  requests.set(data.id, false);
  navigator.locks.request("mc-browser:" + data.base, () => handle(data))
    .catch(error => self.postMessage({ type: "error", id: data.id, message: String(error.message || error) }))
    .finally(() => requests.delete(data.id));
};
