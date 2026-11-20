import { WebGLLMWorkerHandler } from "webgllm";
import { Engine, TUNING } from "bench-engine";
import { RMS_PARTS } from "bench-kernels";

const handler = new WebGLLMWorkerHandler();
let dispatches = 0;
let counting = false;
let engine;
let validation;
const defaultMode = TUNING.fusedAdd;
if (defaultMode !== 3) throw Error("Unexpected webgllm fusion default");

const encoder = globalThis.GPUComputePassEncoder?.prototype;
for (const method of ["dispatchWorkgroups", "dispatchWorkgroupsIndirect"]) {
  if (!encoder?.[method]) continue;
  const original = encoder[method];
  encoder[method] = function (...args) {
    if (counting) dispatches++;
    return original.apply(this, args);
  };
}

function snapshot(engine, out, height, next) {
  const dimensions = engine.config.hiddenSize;
  const width = dimensions / 4 + engine.parts;
  const residual = engine.gpu.read(out, {x: 0, y: 0, width, height});
  // The optional second output is packed FP16 in an RGBA32Uint texture.
  let packed = Promise.resolve(null);
  if (next) {
    const rect = {x: dimensions / 4 + RMS_PARTS, y: 0, width: dimensions / 8, height};
    const copy = engine.gpu.copyOut(engine.scaledOf(out), rect);
    const bytes = new Uint8Array(rect.width * height * 16);
    packed = copy.bytes(bytes).then(() => bytes).finally(() => copy.buffer.destroy());
  }
  return Promise.all([residual, packed]);
}

function compare([a, packedA], [b, packedB], dimensions, parts, eps, height) {
  const stride = dimensions + 4 * parts;
  let maxResidualError = 0, maxNormError = 0, maxToleranceRatio = 0, maxCpuNormError = 0;
  for (let row = 0; row < height; row++) {
    const offset = row * stride;
    function inverseRms(buffer) {
      let sum = 0;
      for (let k = 0; k < 4 * parts; k++) sum += buffer[offset + dimensions + k];
      return 1 / Math.sqrt(sum / dimensions + eps);
    }
    const scaleA = inverseRms(a), scaleB = inverseRms(b);
    let referenceSum = 0;
    for (let i = offset; i < offset + dimensions; i++) referenceSum += a[i] * a[i];
    const referenceScale = 1 / Math.sqrt(referenceSum / dimensions + eps);
    for (let i = offset; i < offset + dimensions; i++) {
      const error = Math.abs(a[i] - b[i]);
      const normError = Math.abs(a[i] * scaleA - b[i] * scaleB);
      maxResidualError = Math.max(maxResidualError, error);
      maxNormError = Math.max(maxNormError, normError);
      const reference = a[i] * referenceScale;
      const cpuError = Math.max(Math.abs(a[i] * scaleA - reference), Math.abs(b[i] * scaleB - reference));
      maxCpuNormError = Math.max(maxCpuNormError, cpuError);
      maxToleranceRatio = Math.max(maxToleranceRatio, cpuError / (1e-5 + 1e-4 * Math.abs(reference)));
      maxToleranceRatio = Math.max(maxToleranceRatio, error / (1e-5 + 1e-4 * Math.abs(a[i])),
        normError / (1e-5 + 1e-4 * Math.abs(a[i] * scaleA)));
    }
  }
  const packedEqual = packedA ? packedA.every((v, i) => v === packedB[i]) : null;
  return {height, elements: height * dimensions, maxResidualError, maxNormError, maxCpuNormError, maxToleranceRatio,
    packedEqual, pass: maxToleranceRatio <= 1 && packedEqual !== false};
}

// Untimed distribution check. Force the baseline tokens in the second pass so
// that differences in sampled text cannot change the inputs being compared.
const history = {logits: [], tokens: [], steps: []};
function compareLogits(a, b) {
  let topA = 0, topB = 0, squared = 0, maxError = 0, count = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] === -Infinity && b[i] === -Infinity) continue;
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) throw Error("Non-finite logit");
    if (a[i] > a[topA]) topA = i;
    if (b[i] > b[topB]) topB = i;
    const error = Math.abs(a[i] - b[i]);
    maxError = Math.max(maxError, error);
    squared += error * error;
    count++;
  }
  let sumA = 0, sumB = 0, weightedDifference = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] === -Infinity) continue;
    const mass = Math.exp(a[i] - a[topA]);
    sumA += mass;
    sumB += Math.exp(b[i] - b[topB]);
    weightedDifference += mass * (a[i] - b[i]);
  }
  const klNats = weightedDifference / sumA + b[topB] - a[topA] + Math.log(sumB / sumA);
  return {count, maxError, rmsError: Math.sqrt(squared / count), topA, topB, klNats};
}

function checkDistributions(mode) {
  let step = 0;
  const baseline = mode === "baseline";
  if (baseline) {
    history.logits = [];
    history.tokens = [];
    history.steps = [];
  }
  TUNING.fusedAdd = baseline ? 0 : defaultMode;
  handler.setLogitProcessorRegistry(new Map([["unsloth/Qwen3.5-2B-GGUF", {
    processLogits(logits) {
      if (baseline) {
        history.logits.push(logits.slice());
      } else {
        history.steps.push(compareLogits(history.logits[step], logits));
        logits.fill(-Infinity);
        logits[history.tokens[step]] = 0;
      }
      step++;
      return logits;
    },
    processSampledToken(token) {
      if (baseline) history.tokens.push(token);
      else if (history.tokens[step - 1] !== token) throw Error("Teacher-forced contexts diverged");
    },
    resetState() {}
  }]]));
}

const sampleCalls = {prompt: new Set([0, 1, 23, 40]), decode: new Set([0, 1, 23, 40, 1024, 4097])};
const addNormed = Engine.prototype.addNormed;
Engine.prototype.addNormed = function (h, y, norm, out, rows, split, next) {
  engine = this;
  const phase = rows === 1 ? "decode" : "prompt";
  const call = validation ? validation[phase]++ : -1;
  if (!validation || !sampleCalls[phase].has(call)) {
    return addNormed.call(this, h, y, norm, out, rows, split, next);
  }
  const height = Math.min(rows, 4);
  const args = [h, y, norm, out, rows, split, next];
  const {hiddenSize, normEps} = this.config;
  try {
    TUNING.fusedAdd = 0;
    addNormed.apply(this, args);
    const baseline = snapshot(this, out, height, next);
    TUNING.fusedAdd = defaultMode;
    addNormed.apply(this, args);
    const native = this.sumsInOne(out);
    const fused = snapshot(this, out, height, next);
    validation.samples.push(Promise.all([baseline, fused]).then(([a, b]) =>
      ({phase, call, native, ...compare(a, b, hiddenSize, this.parts, normEps, height)})));
  } finally {
    TUNING.fusedAdd = defaultMode;
  }
};

self.onmessage = async (event) => {
  if (!event.data.benchmark) return handler.onmessage(event);
  const {command, mode} = event.data;
  try {
    let value;
    if (command === "logits") {
      checkDistributions(mode);
    } else if (command === "logitsDone") {
      handler.setLogitProcessorRegistry(undefined);
      value = history.steps;
    } else if (command === "begin") {
      TUNING.fusedAdd = mode === "baseline" ? 0 : defaultMode;
      counting = true;
      dispatches = 0;
      validation = mode === "validate" ? {prompt: 0, decode: 0, samples: []} : null;
    } else if (command === "end") {
      counting = false;
      const gpu = engine.gpu;
      const isWebGPU = "nativeProgram" in gpu;
      value = {backend: isWebGPU ? "webgpu" : "webgl", renderer: gpu.limits.renderer,
        dispatches, gpuBytes: gpu.bytes, fusionMode: TUNING.fusedAdd};
      if (isWebGPU) {
        const info = gpu.device.adapterInfo;
        value.adapter = {vendor: info.vendor, architecture: info.architecture, fallback: info.isFallbackAdapter};
        if (info.isFallbackAdapter || !encoder) throw Error("Hardware WebGPU and dispatch instrumentation required");
      }
      if (validation) value.samples = await Promise.all(validation.samples);
      validation = null;
    }
    postMessage({benchmarkReply: true, value});
  } catch (error) {
    postMessage({benchmarkReply: true, error: String(error)});
  }
};
