// CPU oracle starts from explicit weights and known codes; outputs use exact half-representable values.
import {GL, Gpu} from "../../frontend/node_modules/webgllm/dist/gpu/gl.js";
import {WebGpu} from "../../frontend/node_modules/webgllm/dist/gpu/webgpu.js";
import {HEADER, PAIR_TO_F32} from "../../frontend/node_modules/webgllm/dist/gpu/kernels.js";
import {allocate, loadMatrix, upload} from "../../frontend/int2/qwen-weights.js";
import {draw} from "../../frontend/int2/qwen-kernels.js";

export async function verify(backend) {
  const gpu = backend === "WebGPU" ? await WebGpu.create() : new Gpu(new OffscreenCanvas(1, 1));
  if (!gpu) throw Error("Requested test GPU unavailable");
  try {
    const K = 256, rows = 3, N = 12, tables = 2;
    const bytes = new Map(), expected = [];
    const parts = [{name: "a", rows: 4, perm: [2, 0, 3, 1]}, {name: "b", rows: 8}];
    for (const [partIndex, part] of parts.entries()) {
      const centers = [-2,-1,0,1, 0,1,2,3].map(x => x * (partIndex + 1));
      const raw = new Uint8Array(32 + part.rows * K / 8 * 3);
      new Float32Array(raw.buffer, 0, 8).set(centers);
      const matrix = [];
      for (let row = 0; row < part.rows; row++) {
        const values = [];
        for (let k = 0; k < K; k++) {
          const group = Math.floor(k / 8), table = (row + group) % 2;
          const code = (Math.floor(k / 3) + row + partIndex) % 4;
          const offset = 32 + 3 * (row * K / 8 + group);
          raw[offset] = table;
          raw[offset + 1 + ((k >> 2) & 1)] |= code << (2 * (k % 4));
          values.push(centers[table * 4 + code]);
        }
        matrix.push(values);
      }
      expected.push(...(part.perm ?? matrix.map((_, i) => i)).map(i => matrix[i]));
      bytes.set(part.name, raw);
    }
    const m = await loadMatrix(K, parts, name => ({dims: [K, parts.find(p => p.name === name).rows], int2:{tables}}),
      {take: name => bytes.get(name), release() {}});
    const w = allocate(gpu, GL, m, N);
    upload(gpu, GL, w, m, 0);
    const halves = [0xbc00,0,0x3c00,0x4000];
    const activation = (r,k) => ((Math.floor(k / 5) + r) % 4) - 1;
    const input = Uint32Array.from({length: K * rows / 2}, (_, i) => {
      const row = Math.floor(i * 2 / K), k = (2*i) % K;
      return halves[activation(row,k)+1] | (halves[activation(row,k+1)+1] << 16);
    });
    const a = gpu.texture(GL.RGBA32UI, K/8, rows, {format: GL.RGBA_INTEGER, type: GL.UNSIGNED_INT, pixels: input});
    const engine = {gpu, logitRows: 2, slicing: new Map(), glColumnBands: () => ({})};
    const errors = {};
    for (const mode of ["split","head","pair"]) {
      const width = mode === "head" ? 2 : N/4;
      const slices = mode === "split" ? 2 : 1;
      const height = mode === "pair" ? Math.ceil(rows / 2) : rows * (mode === "head" ? 2 : slices);
      let out = gpu.texture(mode === "pair" ? GL.RGBA32UI : GL.RGBA32F, width, height);
      await draw(engine, HEADER, mode, w, a, out, rows, 0, slices);
      if (mode === "pair") {
        const floats = gpu.texture(GL.RGBA32F, width, rows);
        gpu.run({program:gpu.program(PAIR_TO_F32), inputs:{uX:out}, output:floats});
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
        max = Math.max(max, Math.abs(cpu - sum));
      }
      if (max !== 0) throw Error(mode + " projection disagrees with CPU by " + max);
      errors[mode] = max;
    }
    return errors;
  } finally { gpu.dispose(); }
}
