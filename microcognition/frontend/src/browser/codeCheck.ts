// Generated Python runs without the application's origin, network or saved workspace.
async function assets() {
  async function blob(path: string) {
    const response = await fetch(new URL(path, document.baseURI));
    if (!response.ok) throw new Error("Could not load the isolated code checker.");
    return response.blob();
  }
  const sources = await Promise.all(["browser/pyodide.asm.js", "browser/pyodide.js", "python-check-worker.js"].map(blob));
  const script = new Blob(sources.flatMap(source => [source, "\n"]), {type: "text/javascript"});
  const names = ["pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"];
  const files = Object.fromEntries(await Promise.all(names.map(async name => [name, await blob("browser/" + name)])));
  const html = await (await blob("python-check.html")).text();
  return {script, files, html};
}
let runtime: ReturnType<typeof assets> | undefined;

export async function checkPython(code: string, timeout: number, signal: AbortSignal) {
  const data = await (runtime ??= assets().catch(error => {runtime = undefined; throw error;}));
  signal.throwIfAborted();
  const frame = document.createElement("iframe");
  frame.sandbox.add("allow-scripts");
  frame.hidden = true;
  frame.srcdoc = data.html;
  const channel = new MessageChannel();
  let timer: ReturnType<typeof setTimeout>;
  let stop: (() => void) | undefined;
  try {
    return await new Promise(resolve => {
      stop = () => resolve({error: "Stopped."});
      signal.addEventListener("abort", stop, {once:true});
      timer = setTimeout(() => resolve({error:"Code checker timed out."}), 35000 + timeout);
      channel.port1.onmessage = event => resolve(event.data);
      frame.onload = () => frame.contentWindow?.postMessage({...data, code, timeout}, "*", [channel.port2]);
      document.body.append(frame);
    });
  } finally {
    clearTimeout(timer!);
    if (stop) signal.removeEventListener("abort", stop);
    channel.port1.close();
    frame.remove();
  }
}
