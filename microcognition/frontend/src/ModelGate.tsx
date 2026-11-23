import { useEffect, useState, type ReactNode } from "react";
import { localProvider } from "./localProvider";

export function ModelGate({ endpoint, active, onConnect, children }: {
  endpoint: string; active: boolean; onConnect: (address: string) => void; children: ReactNode;
}) {
  const [ready, setReady] = useState(false);
  const [status, setStatus] = useState("Opening workspace…");
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!active || ready) return;
    const controller = new AbortController();
    const { signal } = controller;
    async function prepare() {
      // StrictMode can unmount before the first effect has started any I/O.
      await Promise.resolve();
      signal.throwIfAborted();
      if (!endpoint) {
        const { prepareIsolation } = await import("./browser/isolation");
        if (await prepareIsolation()) return; // The isolated page resumes startup after reload.
        signal.throwIfAborted();
        void localProvider("").status().catch(() => { /* Workspace tools retry on demand. */ });
        const { default: preload } = await import("./browser/preloadModels");
        await preload(signal, text => { if (!signal.aborted) setStatus(text); });
        if (!signal.aborted && localStorage.getItem("mc-browser-reminders") === "true")
          (await import("./browser/transport")).startReminderChecks();
      } else {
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
      <p role="status">{endpoint ? "Connecting to inference service…" : status}</p>
    </>}
  </div>;
}
