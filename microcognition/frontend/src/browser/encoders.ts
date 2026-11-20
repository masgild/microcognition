import { Tokenizer } from "@huggingface/tokenizers";

import { encoderTensors, decodeVector, palette, readWord } from "@microcognition/int2/format.js";
import { packedWeights, preferWebGPU, int2Root } from "./profile";

type CpuPotion = {
  tokenizer: Tokenizer;
  dim: number;
  packed?: { group: number; tables: number; centers: Float32Array; data: Uint8Array; groupsPerRow: number; bytesPerGroup: number };
  dense?: Float32Array;
};

type CpuTinyBert = {
  tokenizer: Tokenizer;
  weights: Record<string, Float32Array>;
};

let setup: Promise<string> | undefined;
export function encoderDevice() {
  return setup ??= detectDevice().catch(error => { setup = undefined; throw error; });
}
async function detectDevice() {
  if (preferWebGPU && typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      const fallback = (adapter as (GPUAdapter & { isFallbackAdapter?: boolean }) | null)?.isFallbackAdapter === true;
      if (adapter && !fallback) return "WebGPU";
    } catch { /* Fall back to WebGL 2 reporting. */ }
  }
  return "WebGL 2";
}

let potionPromise: Promise<CpuPotion> | undefined;
let tinybertPromise: Promise<CpuTinyBert> | undefined;
const repositories = {
  potion: "minishlab/potion-base-2M/resolve/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da",
  tinybert: "cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
} as const;

async function cachedFetch(url: string) {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open("mc-tokenizers-v1");
      const hit = await cache.match(url);
      if (hit) return hit;
      const response = await fetch(url);
      if (response.ok) void cache.put(url, response.clone()).catch(() => undefined);
      return response;
    } catch { /* Private mode or unavailable Cache Storage. */ }
  }
  return fetch(url);
}

async function fetchRepoFile(name: keyof typeof repositories, path: string, cacheable = false) {
  const url = `https://huggingface.co/${repositories[name]}/${path}`;
  const response = await (cacheable ? cachedFetch(url) : fetch(url));
  if (!response.ok) throw new Error(`Could not load ${name}/${path} (HTTP ${response.status}).`);
  return response;
}

async function fetchModelAssets(name: keyof typeof repositories) {
  return Promise.all([
    fetchRepoFile(name, "tokenizer_config.json", true).then(r => r.json()),
    fetchRepoFile(name, "tokenizer.json", true).then(r => r.json()),
    (packedWeights ? fetch(int2Root + "/" + name + ".mci").then(r => {
      if (!r.ok) throw Error("Unable to load packed " + name + " weights (" + r.status + ")");
      return r;
    }) : fetchRepoFile(name, "model.safetensors", false)).then(r => r.arrayBuffer()),
  ]);
}

async function loadPotion(): Promise<CpuPotion> {
  const [config, vocab, buffer] = await fetchModelAssets("potion");
  const tokenizer = new Tokenizer(vocab, config);
  if (packedWeights) {
    const t = encoderTensors(buffer).get("embeddings");
    if (!t || t.shape.length !== 2) throw Error("Missing packed POTION embeddings.");
    const dim = t.shape[1];
    return {
      tokenizer,
      dim,
      packed: {
        group: t.group,
        tables: t.tables,
        centers: palette(t.bytes, t.tables),
        data: t.bytes.subarray(t.tables * 16),
        groupsPerRow: dim / t.group,
        bytesPerGroup: 1 + t.group / 4,
      },
    };
  }
  const offset = 8 + Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, offset - 8))) as Record<
    string, { dtype: string; data_offsets: number[]; shape: number[] }
  >;
  const entry = header.embeddings;
  if (!entry || entry.dtype !== "F32") throw Error("Missing POTION embeddings.");
  const [start, end] = entry.data_offsets;
  return { tokenizer, dim: entry.shape[1], dense: new Float32Array(buffer, offset + start, (end - start) / 4) };
}

function potionEncoder() {
  return potionPromise ??= loadPotion().catch(error => { potionPromise = undefined; throw error; });
}

async function loadTinyBert(): Promise<CpuTinyBert> {
  const [config, vocab, buffer] = await fetchModelAssets("tinybert");
  const weights: Record<string, Float32Array> = {};
  const tokenizer = new Tokenizer(vocab, config);
  if (packedWeights) {
    for (const [key, t] of encoderTensors(buffer)) {
      weights[key] = decodeVector(t.bytes, t);
    }
    return { weights, tokenizer };
  }
  const offset = 8 + Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, offset - 8)));
  for (const [key, entry] of Object.entries(header) as [string, { dtype: string; data_offsets: number[]; shape: number[] }][]) {
    if (entry.dtype !== "F32") continue;
    const [start, end] = entry.data_offsets;
    weights[key] = new Float32Array(buffer, offset + start, (end - start) / 4);
  }
  return { weights, tokenizer };
}

function tinyBertEncoder() {
  return tinybertPromise ??= loadTinyBert().catch(error => { tinybertPromise = undefined; throw error; });
}

export async function embedMany(texts: string[]) {
  return Promise.all(texts.map(text => embed(text)));
}

export async function embed(text: string) {
  const model = await potionEncoder();
  const { tokenizer, dim, packed, dense } = model;
  const unk = tokenizer.token_to_id("[UNK]");
  const ids = tokenizer.encode(text, { add_special_tokens: false }).ids.filter(id => id !== unk);
  if (!ids.length) return Array(dim).fill(0);
  const acc = new Float32Array(dim);
  if (packed) {
    const { group, tables, centers, data, groupsPerRow, bytesPerGroup } = packed;
    const rowBytes = groupsPerRow * bytesPerGroup;
    const shift = group * 2;
    for (const id of ids) {
      const rowOffset = id * rowBytes;
      for (let g = 0; g < groupsPerRow; g++) {
        const word = readWord(data, rowOffset + g * bytesPerGroup, tables, 0, group);
        const base = (word >>> shift) * 4;
        const col = g * group;
        for (let lane = 0; lane < group; lane++) {
          acc[col + lane] += centers[base + ((word >>> (2 * lane)) & 3)];
        }
      }
    }
  } else if (dense) {
    for (const id of ids) {
      const base = id * dim;
      for (let j = 0; j < dim; j++) acc[j] += dense[base + j];
    }
  }
  const invCount = 1 / ids.length;
  let sumSq = 0;
  for (let j = 0; j < dim; j++) {
    acc[j] *= invCount;
    sumSq += acc[j] * acc[j];
  }
  const invNorm = 1 / Math.max(Math.sqrt(sumSq), 1e-12);
  for (let j = 0; j < dim; j++) acc[j] *= invNorm;
  return Array.from(acc);
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7) for exact BERT GELU.
function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}

function linear(x: Float32Array, rows: number, inDim: number, outDim: number, w: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(rows * outDim);
  for (let r = 0; r < rows; r++) {
    const xBase = r * inDim;
    const oBase = r * outDim;
    for (let o = 0; o < outDim; o++) {
      let sum = b[o];
      const wBase = o * inDim;
      for (let k = 0; k < inDim; k++) sum += x[xBase + k] * w[wBase + k];
      out[oBase + o] = sum;
    }
  }
  return out;
}

function layerNormInPlace(x: Float32Array, rows: number, dim: number, gamma: Float32Array, beta: Float32Array) {
  for (let r = 0; r < rows; r++) {
    const base = r * dim;
    let mean = 0;
    for (let d = 0; d < dim; d++) mean += x[base + d];
    mean /= dim;
    let variance = 0;
    for (let d = 0; d < dim; d++) {
      const diff = x[base + d] - mean;
      variance += diff * diff;
    }
    const invStd = 1 / Math.sqrt(variance / dim + 1e-12);
    for (let d = 0; d < dim; d++) {
      x[base + d] = (x[base + d] - mean) * invStd * gamma[d] + beta[d];
    }
  }
}

export async function rank(query: string, passage: string) {
  const { weights: w, tokenizer } = await tinyBertEncoder();
  const a = tokenizer.encode(query, { add_special_tokens: false }).ids;
  const b = tokenizer.encode(passage, { add_special_tokens: false }).ids;
  while (a.length + b.length > 509) (a.length > b.length ? a : b).pop();
  const ids = [101, ...a, 102, ...b, 102];
  const n = ids.length;
  const dim = 128;
  const e = "bert.embeddings.";
  const wordEmb = w[e + "word_embeddings.weight"];
  const typeEmb = w[e + "token_type_embeddings.weight"];
  const posEmb = w[e + "position_embeddings.weight"];
  let x: Float32Array = new Float32Array(n * dim);
  for (let t = 0; t < n; t++) {
    const wBase = ids[t] * dim;
    const tBase = (t >= a.length + 2 ? 1 : 0) * dim;
    const pBase = t * dim;
    for (let d = 0; d < dim; d++) {
      x[pBase + d] = wordEmb[wBase + d] + typeEmb[tBase + d] + posEmb[pBase + d];
    }
  }
  layerNormInPlace(x, n, dim, w[e + "LayerNorm.weight"], w[e + "LayerNorm.bias"]);

  const scores = new Float32Array(n);
  const invSqrt2 = 1 / Math.SQRT2;
  for (let i = 0; i < 2; i++) {
    const layer = `bert.encoder.layer.${i}.`;
    const q = linear(x, n, dim, dim, w[layer + "attention.self.query.weight"], w[layer + "attention.self.query.bias"]);
    const k = linear(x, n, dim, dim, w[layer + "attention.self.key.weight"], w[layer + "attention.self.key.bias"]);
    const v = linear(x, n, dim, dim, w[layer + "attention.self.value.weight"], w[layer + "attention.self.value.bias"]);
    const ctx = new Float32Array(n * dim);
    for (let h = 0; h < 2; h++) {
      const hOff = h * 64;
      for (let t = 0; t < n; t++) {
        const qBase = t * dim + hOff;
        let maxScore = -Infinity;
        for (let s = 0; s < n; s++) {
          const kBase = s * dim + hOff;
          let dot = 0;
          for (let d = 0; d < 64; d++) dot += q[qBase + d] * k[kBase + d];
          const sc = dot * 0.125;
          scores[s] = sc;
          if (sc > maxScore) maxScore = sc;
        }
        let sumExp = 0;
        for (let s = 0; s < n; s++) {
          const ex = Math.exp(scores[s] - maxScore);
          scores[s] = ex;
          sumExp += ex;
        }
        const invSum = 1 / sumExp;
        const cBase = t * dim + hOff;
        for (let s = 0; s < n; s++) {
          const prob = scores[s] * invSum;
          const vBase = s * dim + hOff;
          for (let d = 0; d < 64; d++) ctx[cBase + d] += prob * v[vBase + d];
        }
      }
    }
    const attnOut = linear(ctx, n, dim, dim, w[layer + "attention.output.dense.weight"], w[layer + "attention.output.dense.bias"]);
    for (let j = 0; j < x.length; j++) attnOut[j] += x[j];
    layerNormInPlace(attnOut, n, dim, w[layer + "attention.output.LayerNorm.weight"], w[layer + "attention.output.LayerNorm.bias"]);

    const ff = linear(attnOut, n, dim, 512, w[layer + "intermediate.dense.weight"], w[layer + "intermediate.dense.bias"]);
    for (let j = 0; j < ff.length; j++) {
      const val = ff[j];
      ff[j] = 0.5 * val * (1 + erfApprox(val * invSqrt2));
    }
    const ffOut = linear(ff, n, 512, dim, w[layer + "output.dense.weight"], w[layer + "output.dense.bias"]);
    for (let j = 0; j < attnOut.length; j++) ffOut[j] += attnOut[j];
    layerNormInPlace(ffOut, n, dim, w[layer + "output.LayerNorm.weight"], w[layer + "output.LayerNorm.bias"]);
    x = ffOut;
  }

  const cls = linear(x.subarray(0, dim), 1, dim, dim, w["bert.pooler.dense.weight"], w["bert.pooler.dense.bias"]);
  for (let d = 0; d < dim; d++) cls[d] = Math.tanh(cls[d]);
  return linear(cls, 1, dim, 1, w["classifier.weight"], w["classifier.bias"])[0];
}
