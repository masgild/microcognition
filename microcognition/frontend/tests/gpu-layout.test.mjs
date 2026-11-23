import assert from "node:assert/strict";
import test from "node:test";
import { loadMatrix } from "../int2/qwen-weights.js";

test("pre-interleaved Q and gate head ranges reconstruct the original projection", async () => {
  const K = 32, rows = 16, stride = K / 8;
  const raw = new Uint8Array(16 + rows * stride * 4);
  const words = new Uint32Array(raw.buffer, 16);
  for (let i = 0; i < words.length; i++) words[i] = (i % 24) | (((i + 1) % 24) << 16);
  const gpu = raw.slice();
  const packed = new Uint32Array(gpu.buffer, 16);
  for (let r = 0; r < rows; r++) for (let k = 0; k < stride; k++) {
    packed[((r >>> 2) * stride + k) * 4 + (r & 3)] = words[r * stride + k];
  }
  const parts = [
    {name: "q", rows: 8, tensorRows: rows, perm: [0,1,2,3,8,9,10,11]},
    {name: "k", rows},
    {name: "q", rows: 8, tensorRows: rows, perm: [4,5,6,7,12,13,14,15]},
  ];
  const load = gpuReady => loadMatrix(K, parts,
    () => ({dims: [K, rows], int2: {group: 4, tables: 1, gpuReady}}),
    {take: () => gpuReady ? gpu : raw, release() {}});
  assert.deepEqual(await load(true), await load(false));
});
