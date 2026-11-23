import { describe, palette, permutationCodes, readWord } from "./format.js";

let halfHeadEnabled = false;
export function setHalfHeadEnabled(enabled) {
  halfHeadEnabled = enabled;
}

export function readLayout(header) {
  const json = header.metadata.get("microcognition.int2.v1");
  if (json === undefined) return false;
  const layout = JSON.parse(json);
  for (const [name, info] of header.tensors) {
    const item = layout[name];
    if (!item || info.type !== 24) throw Error("Invalid packed GGUF tensor " + name);
    const [dims, group, tables, order] = item;
    info.int2 = describe(dims, group, tables, info.byteLength);
    info.int2.gpuReady = order === "gpu";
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
  const group = parts[0].group ?? 8;
  if (parts.some(p => (p.group ?? 8) !== group) || parts.length > 4) throw Error("Incompatible INT2 projection parts");
  const bounds = [];
  const scales = new Float32Array(group === 4 && parts.length > 1 ? 8192 * parts.length : parts.reduce((n, p) => n + p.centers.length, 0));
  const tableWidth = group === 4 && parts.length > 1 ? 2048 : scales.length / 4;
  // Fast path for pre-interleaved GPU-ready RGBA32UI tensors (zero JS unpacking loop).
  if (group === 4 && parts.length === 1 && parts[0].gpuReady && !parts[0].perm && (parts[0].bytes.byteOffset & 3) === 0) {
    scales.set(parts[0].centers, 0);
    const view = new Uint32Array(parts[0].bytes.buffer, parts[0].bytes.byteOffset, N * stride);
    const quants = parts[0].pooled ? view.slice() : view;
    return {N, K, bits: 2, group, bounds, tableWidth, quants, scales, zeros: null};
  }
  const quants = new Uint32Array(N * stride);
  let row0 = 0, base = 0;
  for (const { rows, perm, bytes, centers, gpuReady } of parts) {
    const tables = centers.length / 4;
    scales.set(centers, base * 4);
    if (group === 4 && gpuReady) {
      const dest = new Uint8Array(quants.buffer, row0 * stride * 4, rows * stride * 4);
      if (!perm) dest.set(bytes);
      else {
        // Qwen Q and gate rows form contiguous whole heads in alternating order.
        for (let r = 0; r < rows;) {
          const src = perm[r];
          let end = r + 1;
          while (end < rows && perm[end] === src + end - r) end++;
          if ((src | r | (end - r)) & 3) throw Error("Unaligned GPU-ready row permutation");
          dest.set(bytes.subarray(src * stride * 4, (src + end - r) * stride * 4), r * stride * 4);
          r = end;
        }
      }
    } else if (group === 4) {
      const aligned = (bytes.byteOffset & 1) === 0;
      const words16 = aligned ? new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> 1) : null;
      const rowWords = stride * 2;
      for (let r = 0; r < rows; r++) {
        const out = r + row0;
        const srcRow = perm ? perm[r] : r;
        let dest = (out >>> 2) * stride * 4 + (out & 3);
        if (words16) {
          let offset = srcRow * rowWords;
          for (let k = 0; k < stride; k++, dest += 4, offset += 2) {
            const lo = words16[offset];
            const hi = words16[offset + 1];
            if ((lo >>> 5) >= tables || (hi >>> 5) >= tables || (lo & 31) >= 24 || (hi & 31) >= 24)
              throw Error("Invalid INT2 quartet");
            quants[dest] = lo | (hi << 16);
          }
        } else {
          let offset = srcRow * stride * 4;
          for (let k = 0; k < stride; k++, dest += 4, offset += 4) {
            const lo = bytes[offset] | (bytes[offset + 1] << 8);
            const hi = bytes[offset + 2] | (bytes[offset + 3] << 8);
            if ((lo >>> 5) >= tables || (hi >>> 5) >= tables || (lo & 31) >= 24 || (hi & 31) >= 24)
              throw Error("Invalid INT2 quartet");
            quants[dest] = lo | (hi << 16);
          }
        }
      }
    } else {
      for (let r = 0; r < rows; r++) {
        const out = r + row0;
        let offset = (perm ? perm[r] : r) * stride * 3;
        let dest = (out >>> 2) * stride * 4 + (out & 3);
        for (let k = 0; k < stride; k++, dest += 4, offset += 3) {
          quants[dest] = readWord(bytes, offset, tables, base);
        }
      }
    }
    base += group === 4 ? tableWidth : tables;
    row0 += rows;
    if (row0 < N) bounds.push(row0 / 4);
  }
  return { N, K, bits: 2, group, bounds, tableWidth, quants, scales, zeros: null };
}

export async function loadMatrix(K, parts, tensor, plan) {
  const loaded = new Map();
  try {
    for (const { name, rows, tensorRows = rows } of parts) {
      const t = tensor(name);
      if (t.dims.length !== 2 || t.dims[0] !== K || t.dims[1] !== tensorRows)
        throw Error("Unexpected dimensions for " + name);
      if (!loaded.has(name)) {
        const raw = await plan.take(name);
        loaded.set(name, { raw, pooled: true, group: t.int2.group, gpuReady: t.int2.gpuReady, centers: palette(raw, t.int2.tables), bytes: raw.subarray(t.int2.tables * 16) });
      }
    }
    return matrix(K, parts.map(p => ({ ...p, ...loaded.get(p.name) })));
  } finally {
    for (const { raw } of loaded.values()) plan.release(raw);
  }
}

export async function* embeddingChunks(source, info) {
  const [K, N] = info.dims;
  const prefix = info.int2.tables * 16;
  const centers = palette(await source.read(info.offset, prefix), info.int2.tables);
  const bytesPerRow = K / info.int2.group * (1 + info.int2.group / 4);
  const chunkRows = 8192;
  let nextRead = N > 0 ? source.read(info.offset + prefix, Math.min(chunkRows, N) * bytesPerRow) : null;
  for (let row0 = 0; row0 < N; row0 += chunkRows) {
    const rows = Math.min(chunkRows, N - row0);
    const bytes = await nextRead;
    const nextRow = row0 + chunkRows;
    nextRead = nextRow < N
      ? source.read(info.offset + prefix + nextRow * bytesPerRow, Math.min(chunkRows, N - nextRow) * bytesPerRow)
      : null;
    yield { kind: "embedding", row0, totalRows: N, value: matrix(K, [{ rows, bytes, centers, group: info.int2.group, gpuReady: info.int2.gpuReady }]) };
  }
}

export function sampleRow(m, row) {
  const base = m.group === 4 ? m.tableWidth * m.bounds.filter(end => (row >>> 2) >= end).length : 0;
  return Float32Array.from({ length: m.K }, (_, i) => {
    const word = m.quants[((row >>> 2) * (m.K / 8) + (i >>> 3)) * 4 + (row & 3)];
    if (m.group === 4) {
      const half = (word >>> ((i & 4) ? 16 : 0)) & 65535;
      return m.scales[(base + (half >>> 5)) * 4 + ((permutationCodes[half & 31] >>> ((i & 3) * 2)) & 3)];
    }
    return m.scales[(word >>> 16) * 4 + ((word >>> ((i & 7) * 2)) & 3)];
  });
}

export function allocate(gpu, gl, m, N, layer = false) {
  const texels = N * m.K / 32;
  // Whole 4-row blocks per texture row, including smaller device limits.
  const stride = m.K / 8;
  const width = Math.min(texels, stride * Math.max(1, 2 ** Math.floor(Math.log2(gpu.limits.maxTextureSize / stride))));
  const height = Math.ceil(texels / width);
  if (height > gpu.limits.maxTextureSize || width > gpu.limits.maxTextureSize)
    throw Error("INT2 matrix exceeds the device texture limit");
  const paletteRows = m.scales.length / (4 * m.tableWidth);
  const limit = gpu.device?.limits.maxStorageBufferBindingSize ?? 0;
  // The tied embedding also serves a texture-based gather. Store only ordinary
  // projection layers as buffers, and keep one resident copy of each matrix.
  const buffered = layer && typeof Float16Array === "function" &&
    m.quants.byteLength <= limit && m.scales.length * 2 <= limit;
  const quants = buffered
    ? gpu.storage(m.quants.byteLength, width, height)
    : gpu.texture(gl.RGBA32UI, width, height);
  const scales = buffered
    ? gpu.storage(m.scales.length * 2, m.tableWidth, paletteRows)
    : gpu.texture(gl.RGBA16F, m.tableWidth, paletteRows, { format: gl.RGBA, type: gl.FLOAT, pixels: m.scales });
  if (buffered) gpu.device.queue.writeBuffer(scales.tex, 0, new Float16Array(m.scales));
  // Four half products can sum to at most 65504 even for maximal h2 inputs.
  const halfDot = halfHeadEnabled && !layer && !!gpu.device?.features.has("shader-f16") && m.scales.every(x => Math.abs(x) <= 0.25);
  return { buffered, halfDot, N, K: m.K, bits: 2, group: m.group, bounds: m.bounds, groups: N / 4, blocks: m.K / 32, quants, scales };
}

export function upload(gpu, gl, w, m, row0) {
  if (w.buffered) {
    gpu.device.queue.writeBuffer(w.quants.tex, row0 * m.K / 2, m.quants);
    return;
  }
  const width = w.quants.width;
  let pos = row0 * w.K / 32;
  let src = 0;
  const end = pos + m.quants.length / 4;
  while (pos < end) {
    const x = pos % width;
    const count = x || end - pos < width ? Math.min(width - x, end - pos) : Math.floor((end - pos) / width) * width;
    const cols = Math.min(count, width);
    gpu.write(w.quants, { x, y: Math.floor(pos / width), width: cols, height: count / cols },
      { format: gl.RGBA_INTEGER, type: gl.UNSIGNED_INT, pixels: m.quants.subarray(src, src + count * 4) });
    pos += count;
    src += count * 4;
  }
}
