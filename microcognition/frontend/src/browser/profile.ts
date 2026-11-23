// Use the same weight files on localhost and at the Pages repository subpath.
const options = new URLSearchParams(location.search);
const weights = options.get("weights");
export const packedVersion = weights === "int2-v1" ? "v1" : "v2";
export const preferWebGPU = options.get("gpu") !== "webgl";
export const int2Root = new URL(`int2-${packedVersion}/`, document.baseURI).href.replace(/\/$/, "");

async function preferOriginal() {
  const mobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) ||
    (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
  if (!preferWebGPU || !navigator.gpu || mobile) return false;
  try {
    type Adapter = GPUAdapter & { info?: { isFallbackAdapter?: boolean }; isFallbackAdapter?: boolean };
    const adapter: Adapter | null = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    // Buffer size is a capability heuristic. WebGPU does not report available VRAM.
    return Boolean(adapter && !adapter.info?.isFallbackAdapter && !adapter.isFallbackAdapter &&
      (adapter.features.has("shader-f16") || adapter.features.has("subgroups")) &&
      adapter.limits.maxBufferSize >= 1024 ** 3);
  } catch {
    return false;
  }
}

export const packedWeights = weights !== "original" && !(((!weights && import.meta.env.MODE !== "ffn3072") || weights === "auto") && await preferOriginal());
