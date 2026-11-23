import { useEffect, useState, type ReactNode } from "react";

export function ModelGate({ active, children }: {
  active: boolean; children: ReactNode;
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
      const { prepareIsolation } = await import("./browser/isolation");
      if (await prepareIsolation()) return; // The isolated page resumes startup after reload.
      signal.throwIfAborted();
      const { default: preload } = await import("./browser/preloadModels");
      await preload(signal, text => { if (!signal.aborted) setStatus(text); });
      if (!signal.aborted) setReady(true);
    }
    void prepare().catch(e => {
      if (!signal.aborted) setError(e instanceof Error ? e.message : String(e));
    });
    return () => controller.abort();
  }, [active, ready, attempt]);

  if (ready) return children;
  return <div className="home-loading">
    {error ? <>
      <p role="alert">{error}</p>
      <button onClick={() => { setError(""); setAttempt(n => n + 1); }}>Retry</button>
    </> : <>
      <span className="home-loading-track" aria-hidden="true" />
      <p role="status">{status}</p>
    </>}
  </div>;
}
