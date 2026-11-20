import { Tokenizer } from "@huggingface/tokenizers";
import * as tf from "@tensorflow/tfjs";

import {encoderTensors, decodeVector} from "@microcognition/int2/format.js";
import {packedOp, packedMatrix, type PackedMatrix} from "./encoderKernels";
import {packedWeights, preferWebGPU, int2Root} from "./profile";

type Encoder = {tokenizer: Tokenizer; weights: Record<string, tf.Tensor>; matrices: Record<string, PackedMatrix>};
let setup: Promise<string> | undefined;
export function encoderDevice() {
  return setup ??= selectBackend().catch(error => { setup = undefined; throw error; });
}
async function selectBackend() {
  if (preferWebGPU && navigator.gpu) {
    try {
      await import("@tensorflow/tfjs-backend-webgpu");
      if (await tf.setBackend("webgpu")) return "WebGPU";
    } catch { /* Try WebGL after adapter or device initialization fails. */ }
  }
  if (!await tf.setBackend("webgl") || tf.env().getNumber("WEBGL_VERSION") < 2)
    throw Error("The encoders require WebGPU or WebGL 2.");
  if (packedWeights && (!tf.env().getBool("WEBGL_RENDER_FLOAT32_ENABLED") || tf.env().getBool("WEBGL_FORCE_F16_TEXTURES")))
    throw Error("Packed INT2 inference on WebGL requires float32 textures.");
  return "WebGL 2";
}
const pending = new Map<string, Promise<Encoder>>();
const repositories = {
  potion: "minishlab/potion-base-2M/resolve/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da",
  tinybert: "cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
} as const;

async function load(name: keyof typeof repositories): Promise<Encoder> {
  await encoderDevice();
  async function file(path: string) {
    const response = await fetch(`https://huggingface.co/${repositories[name]}/${path}`);
    if (!response.ok) throw new Error(`Could not load ${name}/${path} (HTTP ${response.status}).`);
    return response;
  }
  const [config, vocab, buffer] = await Promise.all([
    file("tokenizer_config.json").then(r => r.json()), file("tokenizer.json").then(r => r.json()),
    (packedWeights ? fetch(int2Root + "/" + name + ".mci").then(r => {
      if (!r.ok) throw Error("Unable to load packed " + name + " weights (" + r.status + ")");
      return r;
    }) : file("model.safetensors")).then(r => r.arrayBuffer()),
  ]);
  const weights: Record<string, tf.Tensor> = {};
  const matrices: Record<string, PackedMatrix> = {};
  const tokenizer = new Tokenizer(vocab, config);
  if (packedWeights) {
    tf.tidy(() => {
      for (const [key, t] of encoderTensors(buffer)) {
        if (t.shape.length === 2) matrices[key] = packedMatrix(t);
        else weights[key] = tf.tensor(decodeVector(t.bytes, t), t.shape);
      }
      return [...Object.values(weights), ...Object.values(matrices).flatMap(m => [m.words, m.centers])];
    });
    return {weights, matrices, tokenizer};
  }
  const offset = 8 + Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, offset - 8)));
  for (const [key, entry] of Object.entries(header) as [string, {dtype: string; data_offsets: number[]; shape: number[]}][]) {
    if (entry.dtype !== "F32") continue;
    const [start, end] = entry.data_offsets;
    weights[key] = tf.tensor(new Float32Array(buffer, offset + start, (end - start) / 4), entry.shape);
  }
  return {weights, matrices, tokenizer};
}

function encoder(name: keyof typeof repositories) {
  if (!pending.has(name)) pending.set(name, load(name).catch(error => { pending.delete(name); throw error; }));
  return pending.get(name)!;
}

function gather(model: Encoder, key: string, ids: number[]) {
  return model.matrices[key] ? packedOp(model.matrices[key], tf.tensor1d(ids, "int32"), true) : tf.gather(model.weights[key], ids);
}
async function values(result: tf.Tensor) {
  try { return await result.data(); } finally { result.dispose(); }
}

export async function embed(text: string) {
  const model = await encoder("potion");
  const {weights, matrices, tokenizer} = model;
  const ids = tokenizer.encode(text, {add_special_tokens: false}).ids.filter(id => id !== tokenizer.token_to_id("[UNK]"));
  if (!ids.length) return Array((matrices.embeddings ?? weights.embeddings).shape[1]).fill(0);
  return Array.from(await values(tf.tidy(() => {
    const mean = gather(model, "embeddings", ids).mean(0);
    return mean.div(tf.maximum(mean.norm(), 1e-12));
  })));
}

export async function rank(query: string, passage: string) {
  const model = await encoder("tinybert");
  const {weights: w, matrices, tokenizer} = model;
  const a = tokenizer.encode(query, {add_special_tokens: false}).ids;
  const b = tokenizer.encode(passage, {add_special_tokens: false}).ids;
  while (a.length + b.length > 509) (a.length > b.length ? a : b).pop();
  const ids = [101, ...a, 102, ...b, 102];
  const result = tf.tidy(() => {
    const dense = (x: tf.Tensor, key: string) => {
      const matrix = matrices[key + ".weight"];
      return (matrix ? packedOp(matrix, x, false) : tf.matMul(x, w[key + ".weight"], false, true)).add(w[key + ".bias"]);
    };
    const norm = (x: tf.Tensor, key: string) => {
      const {mean, variance} = tf.moments(x, -1, true);
      return x.sub(mean).mul(variance.add(1e-12).rsqrt()).mul(w[key + ".weight"]).add(w[key + ".bias"]);
    };
    const e = "bert.embeddings.";
    const types = ids.map((_, i) => Number(i >= a.length + 2));
    const n = ids.length;
    let x = norm(gather(model, e + "word_embeddings.weight", ids)
      .add(gather(model, e + "token_type_embeddings.weight", types))
      .add(gather(model, e + "position_embeddings.weight", ids.map((_, i) => i))), e + "LayerNorm");
    for (let i = 0; i < 2; i++) {
      const layer = `bert.encoder.layer.${i}.`;
      const heads = (key: string) => dense(x, layer + "attention.self." + key).reshape([n, 2, 64]).transpose([1, 0, 2]);
      const scores = tf.matMul(heads("query"), heads("key"), false, true).div(8).softmax(-1);
      const context = tf.matMul(scores, heads("value")).transpose([1, 0, 2]).reshape([n, 128]);
      x = norm(dense(context, layer + "attention.output.dense").add(x), layer + "attention.output.LayerNorm");
      const ff = dense(x, layer + "intermediate.dense");
      const gelu = ff.mul(0.5).mul(ff.div(Math.SQRT2).erf().add(1));
      x = norm(dense(gelu, layer + "output.dense").add(x), layer + "output.LayerNorm");
    }
    const cls = dense(x.slice([0, 0], [1, 128]), "bert.pooler.dense").tanh();
    return dense(cls, "classifier");
  });
  return (await values(result))[0];
}
