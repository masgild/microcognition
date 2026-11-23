// CPU oracle starts from explicit weights and known codes; outputs use exact half-representable values.
import {GL, Gpu} from "../../frontend/node_modules/webgllm/dist/gpu/gl.js";
import {WebGpu} from "../../frontend/node_modules/webgllm/dist/gpu/webgpu.js";
import {COPY, HEADER, PAIR_TO_F32} from "../../frontend/node_modules/webgllm/dist/gpu/kernels.js";
import {allocate, loadMatrix, setHalfHeadEnabled, upload} from "../../frontend/int2/qwen-weights.js";
import {draw} from "../../frontend/int2/qwen-kernels.js";

export async function verify(backend) {
  const eight = await checkGroup(backend, 8);
  const four = await checkGroup(backend, 4);
  return {eight, four};
}
async function checkGroup(backend, groupSize) {
  const gpu = backend === "WebGPU" ? await WebGpu.create() : new Gpu(new OffscreenCanvas(1, 1));
  if (!gpu) throw Error("Requested test GPU unavailable");
  try {
    const K = 264, rows = 3, N = 12, tables = groupSize === 4 ? 2048 : 2;
    const permutations = [];
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++)
      for (let c = 0; c < 4; c++) for (let d = 0; d < 4; d++)
        if (new Set([a, b, c, d]).size === 4) permutations.push([a, b, c, d]);
    const bytes = new Map(), expected = [];
    const parts = [{name: "a", rows: 4, perm: [2, 0, 3, 1]}, {name: "b", rows: 8}];
    for (const [partIndex, part] of parts.entries()) {
      const centers = Array.from({length: 4 * tables}, (_, i) => ((i % 7) - 3) * (partIndex + 1) / 32);
      const raw = new Uint8Array(tables * 16 + part.rows * K / groupSize * (1 + groupSize / 4));
      // The uploaded f32 values round back to the oracle centers in binary16.
      new Float32Array(raw.buffer, 0, tables * 4).set(centers.map(v => v * (1 + 2 ** -14)));
      const matrix = [];
      for (let row = 0; row < part.rows; row++) {
        const values = [];
        for (let k = 0; k < K; k++) {
          const group = Math.floor(k / groupSize), table = ((row + group) * 1031) % tables;
          const perm = (group + row) % permutations.length;
          const code = groupSize === 4 ? permutations[perm][k % 4] :
            (Math.floor(k / 3) + row + partIndex) % 4;
          const offset = 16 * tables + (1 + groupSize / 4) * (row * K / groupSize + group);
          if (groupSize === 4) {
            const word = (table << 5) | perm;
            raw[offset] = word & 255;
            raw[offset + 1] = word >>> 8;
          } else {
            raw[offset] = table;
            raw[offset + 1 + ((k % groupSize) >> 2)] |= code << (2 * (k % 4));
          }
          values.push(centers[table * 4 + code]);
        }
        matrix.push(values);
      }
      expected.push(...(part.perm ?? matrix.map((_, i) => i)).map(i => matrix[i]));
      if (groupSize === 4 && !part.perm) {
        const stride = K / 8;
        const words = new Uint32Array(raw.buffer, tables * 16);
        const original = words.slice();
        for (let row = 0; row < part.rows; row++) for (let k = 0; k < stride; k++) {
          words[((row >>> 2) * stride + k) * 4 + (row & 3)] = original[row * stride + k];
        }
      }
      bytes.set(part.name, raw);
    }
    const m = await loadMatrix(K, parts, name => ({dims: [K, parts.find(p => p.name === name).rows], int2:{tables, group:groupSize, gpuReady: groupSize === 4 && name === "b"}}),
      {take: name => bytes.get(name), release() {}});
    setHalfHeadEnabled(true);
    const w = allocate(gpu, GL, m, N);
    setHalfHeadEnabled(false);
    upload(gpu, GL, w, m, 0);
    const layer = allocate(gpu, GL, m, N, true);
    upload(gpu, GL, layer, m, 0);
    const halves = [0xbc00,0,0x3c00,0x4000];
    const activation = (r,k) => ((Math.floor(k / 5) + r) % 4) - 1;
    const input = Uint32Array.from({length: K * rows / 2}, (_, i) => {
      const row = Math.floor(i * 2 / K), k = (2*i) % K;
      return halves[activation(row,k)+1] | (halves[activation(row,k+1)+1] << 16);
    });
    const a = gpu.texture(GL.RGBA32UI, K/8, rows, {format: GL.RGBA_INTEGER, type: GL.UNSIGNED_INT, pixels: input});
    const engine = {gpu, logitRows: 2, slicing: new Map(), glColumnBands: () => ({})};
    // Mirror the residual add's padded layout. Row zero is unused so a head
    // reading a nonzero source row must still write to output row zero.
    const rmsColumns = 64, rmsOffset = K / 4, actOffset = rmsOffset + rmsColumns;
    const pitch = actOffset + K / 8;
    const scaled = new Uint32Array((rows + 1) * pitch * 4);
    const residual = new Float32Array(scaled.length);
    const factor = row => row % 2 + 1;
    for (let row = 0; row < rows; row++) {
      const base = (row + 1) * pitch;
      scaled.set(input.subarray(row * K / 2, (row + 1) * K / 2), (base + actOffset) * 4);
      const sums = ((32 / factor(row)) ** 2 - 1) * K;
      residual[(base + rmsOffset) * 4] = sums / 2;
      residual[(base + rmsOffset + 1) * 4] = sums / 2;
    }
    const h = gpu.texture(GL.RGBA32F, pitch, rows + 1, {format: GL.RGBA, type: GL.FLOAT, pixels: residual});
    const prescaled = gpu.texture(GL.RGBA32UI, pitch, rows + 1, {format: GL.RGBA_INTEGER, type: GL.UNSIGNED_INT, pixels: scaled});
    Object.assign(engine, { config: {normEps: 1}, parts: 2, scaledOf: () => prescaled, sumsInOne: () => false });
    const errors = {};
    for (const variant of ["split","head","pair","split-folded","head-folded"]) {
      const [mode, folded] = variant.split("-");
      const width = mode === "head" ? 2 : N/4;
      const slices = mode === "split" ? 2 : 1;
      const height = mode === "pair" ? Math.ceil(rows / 2) : rows * (mode === "head" ? 2 : slices);
      const format = mode === "pair" ? GL.RGBA32UI : mode === "split" ? GL.RGBA16F : GL.RGBA32F;
      let out = gpu.texture(format, width, height);
      await draw(engine, HEADER, mode, mode === "head" ? w : layer, folded ? h : a, out, rows, 0, slices,
        folded ? { row0: 1, rmsColumns } : undefined);
      if (mode === "pair") {
        const floats = gpu.texture(GL.RGBA32F, width, rows);
        gpu.run({program:gpu.program(PAIR_TO_F32), inputs:{uX:out}, output:floats});
        out = floats;
      } else if (mode === "split") {
        const floats = gpu.texture(GL.RGBA32F, width, height);
        gpu.run({program:gpu.program(COPY), inputs:{uX:out}, output:floats});
        out = floats;
      }
      const data = await gpu.read(out);
      let max = 0;
      for (let row = 0; row < rows; row++) for (let n = 0; n < N; n++) {
        let sum = 0;
        for (let split = 0; split < slices; split++) {
          const stride = mode === "head" ? width * 4 * 2 : width * 4 * slices;
          sum += data[row * stride + split * width * 4 + n];
        }
        const cpu = expected[n].reduce((acc,x,k) => acc + x * activation(row,k), 0);
        max = Math.max(max, Math.abs(cpu * (folded ? factor(row) : 1) - sum));
      }
      if (max !== 0) throw Error(variant + " projection disagrees with CPU by " + max);
      errors[variant] = max;
    }
    return errors;
  } finally { gpu.dispose(); }
}
