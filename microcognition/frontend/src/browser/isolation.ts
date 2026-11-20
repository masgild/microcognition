import { canSuspendPython } from "./bridge";

// Finish before mounting React: never reload after someone starts typing.
export async function prepareIsolation(): Promise<boolean> {
  if (canSuspendPython || globalThis.crossOriginIsolated) return false;
  if (!globalThis.isSecureContext || !navigator.serviceWorker) return false;
  const url = new URL(`${import.meta.env.BASE_URL}pages-worker.js`, document.baseURI);
  const key = `mc-isolation-reload:${url.pathname}`;
  try {
    // Only suppress a recent reload we initiated with an active controller.
    if (Date.now() - Number(sessionStorage.getItem(key)) < 30000) return false;
  } catch {
    return false;
  }
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onChange: (() => void) | undefined;
  let finished = false;
  try {
    const controlled = await Promise.race([
      (async () => {
        await navigator.serviceWorker.register(url.href, {
          scope: new URL(".", url).pathname,
          updateViaCache: "none",
        });
        if (finished) return false;
        return new Promise<boolean>((resolve) => {
          onChange = () => {
            if (navigator.serviceWorker.controller?.scriptURL === url.href)
              resolve(true);
          };
          navigator.serviceWorker.addEventListener("controllerchange", onChange);
          onChange();
        });
      })(),
      new Promise<boolean>((resolve) => {
        timer = setTimeout(() => resolve(false), 15000);
      }),
    ]);
    if (controlled) {
      sessionStorage.setItem(key, String(Date.now()));
      location.reload();
      return true;
    }
  } catch {
    // The browser workspace reports isolation errors when a tool is opened.
  } finally {
    finished = true;
    clearTimeout(timer);
    if (onChange)
      navigator.serviceWorker.removeEventListener("controllerchange", onChange);
  }
  return false;
}
