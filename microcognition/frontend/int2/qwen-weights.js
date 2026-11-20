import {describe, palette, readWord} from "./format.js";

export function readLayout(header) {
  const json = header.metadata.get("microcognition.int2.v1");
  if (json === undefined) return false;
  const layout = JSON.parse(json);
  for (const [name, info] of header.tensors) {
    const item = layout[name];
    if (!item || info.type !== 24) throw Error("Invalid packed GGUF tensor " + name);
    const [dims, group, tables] = item;
    info.int2 = describe(dims, group, tables, info.byteLength);
    info.dims = dims;
  }
  return true;
}

// Preserve the runtime's Q/K permutation and concatenated gate/up projections.
// Adjacent RGBA lanes represent four output rows sharing one activation group.
function matrix(K, parts) {
  const N = parts.reduce((n, p) => n + p.rows, 0);
  if (K % 8 || parts.some(p => p.rows % 4)) throw Error("Unaligned Qwen matrix");
  const stride = K / 8;
  const quants = new Uint32Array(N * stride);
  const scales = new Float32Array(parts.reduce((n, p) => n + p.centers.length, 0));
  let row0 = 0, base = 0;
  for (const {rows, perm, bytes, centers} of parts) {
    const tables = centers.length / 4;
    scales.set(centers, base * 4);
    for (let r = 0; r < rows; r++) {
      const out = r + row0;
      let offset = (perm ? perm[r] : r) * stride * 3;
      let dest = (out >>> 2) * stride * 4 + (out & 3);
      for (let k = 0; k < stride; k++, dest += 4, offset += 3)
        quants[dest] = readWord(bytes, offset, tables, base);
    }
    base += tables;
    row0 += rows;
  }
  return {N, K, bits: 2, quants, scales, zeros: null};
}

export async function loadMatrix(K, parts, tensor, plan) {
  const loaded = new Map();
  try {
    for (const {name, rows, tensorRows = rows} of parts) {
      const t = tensor(name);
      if (t.dims.length !== 2 || t.dims[0] !== K || t.dims[1] !== tensorRows)
        throw Error("Unexpected dimensions for " + name);
      if (!loaded.has(name)) {
        const raw = await plan.take(name);
        loaded.set(name, {raw, centers: palette(raw, t.int2.tables), bytes: raw.subarray(t.int2.tables * 16)});
      }
    }
    return matrix(K, parts.map(p => ({...p, ...loaded.get(p.name)})));
  } finally {
    for (const {raw} of loaded.values()) plan.release(raw);
  }
}

export async function* embeddingChunks(source, info) {
  const [K, N] = info.dims;
  const prefix = info.int2.tables * 16;
  const centers = palette(await source.read(info.offset, prefix), info.int2.tables);
  for (let row0 = 0; row0 < N; row0 += 512) {
    const rows = Math.min(512, N - row0);
    const bytes = await source.read(info.offset + prefix + row0 * K / 8 * 3, rows * K / 8 * 3);
    yield {kind: "embedding", row0, totalRows: N, value: matrix(K, [{rows, bytes, centers}])};
  }
}

export function sampleRow(m, row) {
  return Float32Array.from({length: m.K}, (_, i) => {
    const word = m.quants[((row >>> 2) * (m.K / 8) + (i >>> 3)) * 4 + (row & 3)];
    return m.scales[(word >>> 16) * 4 + ((word >>> ((i & 7) * 2)) & 3)];
  });
}

export function allocate(gpu, gl, m, N) {
  const texels = N * m.K / 32;
  // Whole 4-row blocks per texture row, including smaller device limits.
  const stride = m.K / 8;
  const width = Math.min(texels, stride * Math.max(1, 2 ** Math.floor(Math.log2(gpu.limits.maxTextureSize / stride))));
  const height = Math.ceil(texels / width);
  if (height > gpu.limits.maxTextureSize || width > gpu.limits.maxTextureSize)
    throw Error("INT2 matrix exceeds the device texture limit");
  const quants = gpu.texture(gl.RGBA32UI, width, height);
  const scales = gpu.texture(gl.RGBA32F, m.scales.length / 4, 1, {format: gl.RGBA, type: gl.FLOAT, pixels: m.scales});
  return {N, K: m.K, bits: 2, groups: N / 4, blocks: m.K / 32, quants, scales};
}

export function upload(gpu, gl, w, m, row0) {
  const width = w.quants.width;
  let pos = row0 * w.K / 32;
  let src = 0;
  const end = pos + m.quants.length / 4;
  while (pos < end) {
    const x = pos % width;
    const count = x || end - pos < width ? Math.min(width - x, end - pos) : Math.floor((end - pos) / width) * width;
    const cols = Math.min(count, width);
    gpu.write(w.quants, {x, y: Math.floor(pos / width), width: cols, height: count / cols},
      {format: gl.RGBA_INTEGER, type: gl.UNSIGNED_INT, pixels: m.quants.subarray(src, src + count * 4)});
    pos += count;
    src += count * 4;
  }
}
