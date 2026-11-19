// The web lock covers restore, execution and commit across every tab on this site.
let python;
let database;
let cancellation;
let activeId;
const decoder = new TextDecoder();

self.request_cancelled = () => !!cancellation && !!Atomics.load(cancellation, 0);
self.model_call = (json) => {
  const shared = new SharedArrayBuffer(8 + 1024 * 1024);
  const state = new Int32Array(shared, 0, 2);
  self.postMessage({ type: "model", id: activeId, json, shared });
  Atomics.wait(state, 0, 0);
  const result = decoder.decode(new Uint8Array(shared, 8, state[1]).slice());
  if (state[0] === 2) throw new Error(result);
  return result;
};

async function initialize(base) {
  const indexURL = new URL("browser/", base).href;
  const { loadPyodide } = await import(/* @vite-ignore */ indexURL + "pyodide.mjs");
  const py = await loadPyodide({ indexURL });
  await py.loadPackage(["fastapi", "numpy", "pyyaml", "sqlite3", "tzdata", "httpx", "httpcore", "ssl", "certifi"]);
  for (const [file, extractDir] of [["app.zip", "/app"], ["pypdf.whl", "/app"]]) {
    const response = await fetch(indexURL + file);
    if (!response.ok) throw new Error(`Unable to load ${file} (HTTP ${response.status}).`);
    py.unpackArchive(await response.arrayBuffer(), "zip", { extractDir });
  }
  const root = await navigator.storage.getDirectory();
  const folder = await root.getDirectoryHandle(encodeURIComponent(new URL(base).pathname), { create: true });
  database = await folder.getFileHandle("workspace.sqlite", { create: true });
  await restore(py);
  await py.runPythonAsync("import sys\nsys.path.insert(0, '/app')\nfrom browser.service import dispatch");
  return py;
}

async function restore(py) {
  const snapshot = await database.getFile();
  if (snapshot.size) py.FS.writeFile("/workspace.sqlite", new Uint8Array(await snapshot.arrayBuffer()));
}

async function handle({ id, base, method, path, headers, body, cancelled }) {
  cancellation = new Int32Array(cancelled);
  activeId = id;
  if (self.request_cancelled()) throw new Error("Stopped.");
  if (!python) python = await initialize(base);
  else await restore(python);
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
    }
    self.postMessage({ type: "response", id, status, text });
  } finally {
    dispatch.destroy();
  }
}

self.onmessage = ({ data }) => {
  navigator.locks.request("mc-browser:" + data.base, () => handle(data))
    .catch(error => self.postMessage({ type: "error", id: data.id, message: String(error.message || error) }));
};
