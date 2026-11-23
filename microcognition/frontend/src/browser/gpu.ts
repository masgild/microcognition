import { preferWebGPU } from "./profile";

const MIN_TEXTURE_SIZE = 8192;

export type GpuCapabilities = {
  backend: "WebGPU" | "WebGL 2";
  useWebGPU: boolean;
  contextLength: number;
  mobile: boolean;
};

type GpuAdapterLike = GPUAdapter & {
  info?: { isFallbackAdapter?: boolean };
  isFallbackAdapter?: boolean;
};

let probePromise: Promise<GpuCapabilities> | undefined;

export function isMobileDevice(): boolean {
  if (typeof navigator === "undefined") return false;
  return (
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
    (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1)
  );
}

async function probeGpu(): Promise<GpuCapabilities> {
  const mobile = isMobileDevice();
  if (typeof Worker === "undefined") {
    throw new Error("This browser does not support Web Workers required for on-device inference.");
  }

  // 1. Prefer WebGPU when available (desktop, Android Chrome, iOS Safari 26+).
  if (preferWebGPU && typeof navigator !== "undefined" && navigator.gpu) {
    try {
      let adapter = (await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      })) as GpuAdapterLike | null;
      // Some mobile drivers only return an adapter when called without powerPreference.
      if (!adapter) {
        adapter = (await navigator.gpu.requestAdapter()) as GpuAdapterLike | null;
      }
      const isFallback =
        adapter?.info?.isFallbackAdapter === true || adapter?.isFallbackAdapter === true;
      if (adapter && !isFallback) {
        const limits = adapter.limits;
        const constrained =
          mobile ||
          limits.maxBufferSize < 512 * 1024 * 1024 ||
          limits.maxComputeWorkgroupStorageSize < 32768;
        return {
          backend: "WebGPU",
          useWebGPU: true,
          contextLength: constrained ? 2048 : 4096,
          mobile,
        };
      }
    } catch {
      // Fall through to WebGL 2 check.
    }
  }

  // 2. Fall back to WebGL 2 (iOS Safari, Firefox, older Android GPUs, or ?gpu=webgl).
  if (typeof OffscreenCanvas === "undefined") {
    throw new Error(
      "This browser lacks WebGPU and OffscreenCanvas WebGL 2 support required for on-device inference. Please update your browser.",
    );
  }

  let gl: WebGL2RenderingContext | null = null;
  try {
    gl = new OffscreenCanvas(1, 1).getContext("webgl2");
    if (!gl) {
      throw new Error(
        "Neither WebGPU nor WebGL 2 is available on this device. Enable hardware acceleration or update your browser.",
      );
    }
    if (!gl.getExtension("EXT_color_buffer_float")) {
      throw new Error(
        "This GPU does not support floating-point WebGL 2 render targets (EXT_color_buffer_float) and WebGPU is unavailable.",
      );
    }
    const maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE) || 0);
    if (maxTextureSize < MIN_TEXTURE_SIZE) {
      throw new Error(
        `This GPU supports textures up to ${maxTextureSize} px, but on-device inference requires at least ${MIN_TEXTURE_SIZE} px.`,
      );
    }
    return {
      backend: "WebGL 2",
      useWebGPU: false,
      contextLength: mobile || maxTextureSize <= MIN_TEXTURE_SIZE ? 2048 : 4096,
      mobile,
    };
  } finally {
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  }
}

export function detectGpu(): Promise<GpuCapabilities> {
  return (probePromise ??= probeGpu().catch((error) => {
    probePromise = undefined;
    throw error;
  }));
}

