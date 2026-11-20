import { useEffect, useRef, useState, type ReactNode } from "react";
import { localProvider } from "./localProvider";

export function ModelGate({ endpoint, active, onConnect, children }: {
  endpoint: string; active: boolean; onConnect: (address: string) => void; children: ReactNode;
}) {
  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("Opening workspace…");
  const warmChat = useRef<((signal: AbortSignal) => Promise<void>) | undefined>(undefined);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!active || ready) return;
    const controller = new AbortController();
    const { signal } = controller;
    const report = (text: string) => { if (!signal.aborted) setStatus(text); };
    async function prepare() {
      // StrictMode can unmount before the first effect has started any I/O.
      await Promise.resolve();
      signal.throwIfAborted();
      report(endpoint ? "Connecting to inference service…" : "Opening workspace…");
      if (!endpoint) {
        const { prepareIsolation } = await import("./browser/isolation");
        if (await prepareIsolation()) return; // The isolated page resumes startup after reload.
        signal.throwIfAborted();
        report("Preparing Qwen…");
        // Boot Pyodide/SQLite in the service worker in parallel with loading Qwen and encoders.
        const [metadata, warm] = await Promise.all([
          localProvider(endpoint).status(signal),
          import("./browser/preloadModels").then(({ default: preload }) => preload(signal, report)),
        ]);
        warmChat.current = warm;
        if (!metadata.ready) throw new Error("The inference service is still starting.");
        if (localStorage.getItem("mc-browser-reminders") === "true")
          (await import("./browser/transport")).startReminderChecks();
      } else {
        signal.throwIfAborted();
        const metadata = await localProvider(endpoint).status(signal);
        if (!metadata.ready) throw new Error("The inference service is still starting.");
      }
      if (!signal.aborted) setReady(true);
    }
    void prepare().catch(e => {
      if (!signal.aborted) setError(e instanceof Error ? e.message : String(e));
    });
    return () => controller.abort();
  }, [active, ready, endpoint, attempt]);

  useEffect(() => {
    if (!active || !ready || endpoint) return;
    const controller = new AbortController();
    void warmChat.current?.(controller.signal);
    return () => controller.abort();
  }, [active, ready, endpoint]);

  if (ready) return children;
  return <div className="home-loading">
    {error ? <>
      <p role="alert">{error}</p>
      <button onClick={() => { setError(""); setAttempt(n => n + 1); }}>Retry</button>
      <details><summary>Inference backend</summary>
        <form onSubmit={e => {
          e.preventDefault();
          const address = String(new FormData(e.currentTarget).get("address") ?? "").trim();
          onConnect(address);
          setError("");
          setAttempt(n => n + 1);
        }}>
          <label>Service URL <input type="url" name="address" defaultValue={endpoint} placeholder="Leave empty to run on this device" /></label>
          <button>Connect</button>
        </form>
      </details>
    </> : <>
      <span className="home-loading-track" aria-hidden="true" />
      <p role="status">{status}</p>
    </>}
  </div>;
}
