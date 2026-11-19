// This script runs only in a disposable worker inside the sandboxed frame.
self.onmessage = async ({data: {files}}) => {
  const runtime = "https://runtime.invalid/";
  self.fetch = async (url) => {
    const file = String(url).slice(runtime.length);
    if (!Object.hasOwn(files, file)) throw new Error("File unavailable in the code checker.");
    return new Response(files[file], {headers: {"content-type": file.endsWith(".wasm") ? "application/wasm" : "application/octet-stream"}});
  };
  let stdout = "", stderr = "";
  try {
    const python = await loadPyodide({indexURL: runtime, jsglobals: Object.create(null),
      stdout: text => { stdout = (stdout + text + "\n").slice(0, 4096); },
      stderr: text => { stderr = (stderr + text + "\n").slice(0, 4096); }});
    self.onmessage = ({data: {code}}) => {
      try {
        python.runPython(code);
        self.postMessage({exit_code: 0, stdout, stderr});
      } catch (error) {
        self.postMessage({exit_code: 1, stdout, stderr, error: String(error.message).slice(-1024)});
      }
    };
    self.postMessage({ready: true});
  } catch (error) {
    self.postMessage({error: String(error.message).slice(-1024)});
  }
};
