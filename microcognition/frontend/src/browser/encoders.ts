import { Tokenizer } from "@huggingface/tokenizers";
import * as tf from "@tensorflow/tfjs";

type Encoder = { tokenizer: Tokenizer; weights: Record<string, tf.Tensor> };
const pending = new Map<string, Promise<Encoder>>();
const repositories = {
  potion: "minishlab/potion-base-2M/resolve/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da",
  tinybert: "cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
} as const;

async function load(name: keyof typeof repositories): Promise<Encoder> {
  if (!await tf.setBackend("webgl")) throw new Error("The WebGL encoder could not start.");
  async function file(path: string) {
    const response = await fetch(`https://huggingface.co/${repositories[name]}/${path}`);
    if (!response.ok) throw new Error(`Could not load ${name}/${path} (HTTP ${response.status}).`);
    return response;
  }
  const [config, vocab, buffer] = await Promise.all([
    file("tokenizer_config.json").then(r => r.json()), file("tokenizer.json").then(r => r.json()),
    file("model.safetensors").then(r => r.arrayBuffer()),
  ]);
  const offset = 8 + Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, offset - 8)));
  const weights: Record<string, tf.Tensor> = {};
  for (const [key, entry] of Object.entries(header) as [string, {dtype: string; data_offsets: number[]; shape: number[]}][]) {
    if (entry.dtype !== "F32") continue;
    const [start, end] = entry.data_offsets;
    weights[key] = tf.tensor(new Float32Array(buffer, offset + start, (end - start) / 4), entry.shape);
  }
  return { weights, tokenizer: new Tokenizer(vocab, config) };
}

function encoder(name: keyof typeof repositories) {
  if (!pending.has(name)) pending.set(name, load(name).catch(error => { pending.delete(name); throw error; }));
  return pending.get(name)!;
}

export async function embed(text: string) {
  const { weights, tokenizer } = await encoder("potion");
  const ids = tokenizer.encode(text, {add_special_tokens: false}).ids.filter(id => id !== tokenizer.token_to_id("[UNK]"));
  return tf.tidy(() => {
    if (!ids.length) return Array(weights.embeddings.shape[1]).fill(0);
    const mean = tf.gather(weights.embeddings, ids).mean(0);
    return Array.from(mean.div(tf.maximum(mean.norm(), 1e-12)).dataSync());
  });
}

export async function rank(query: string, passage: string) {
  const { weights: w, tokenizer } = await encoder("tinybert");
  const a = tokenizer.encode(query, {add_special_tokens: false}).ids;
  const b = tokenizer.encode(passage, {add_special_tokens: false}).ids;
  while (a.length + b.length > 509) (a.length > b.length ? a : b).pop();
  const ids = [101, ...a, 102, ...b, 102];
  return tf.tidy(() => {
    const dense = (x: tf.Tensor, key: string) => tf.matMul(x, w[key + ".weight"], false, true).add(w[key + ".bias"]);
    const norm = (x: tf.Tensor, key: string) => {
      const {mean, variance} = tf.moments(x, -1, true);
      return x.sub(mean).mul(variance.add(1e-12).rsqrt()).mul(w[key + ".weight"]).add(w[key + ".bias"]);
    };
    const e = "bert.embeddings.";
    const types = ids.map((_, i) => Number(i >= a.length + 2));
    const n = ids.length;
    let x = norm(tf.gather(w[e + "word_embeddings.weight"], ids)
      .add(tf.gather(w[e + "token_type_embeddings.weight"], types))
      .add(w[e + "position_embeddings.weight"].slice([0, 0], [n, 128])), e + "LayerNorm");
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
    return dense(cls, "classifier").dataSync()[0];
  });
}
