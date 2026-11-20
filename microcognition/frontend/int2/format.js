// MCI2 stores four float32 centroids per table and eight 2-bit codes per group.
export function describe(shape, group, tables, length) {
  if (!Array.isArray(shape) || !shape.length || !shape.every(n => Number.isSafeInteger(n) && n > 0) ||
      group !== 8 || !Number.isInteger(tables) || tables < 1 || tables > 256)
    throw Error("Invalid INT2 tensor layout");
  const size = shape.reduce((a, b) => a * b, 1);
  if (!Number.isSafeInteger(size) || length !== tables * 16 + Math.ceil(size / 8) * 3)
    throw Error("Invalid INT2 tensor length");
  return {shape, tables, size};
}

export function palette(bytes, tables) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, tables * 16);
  return Float32Array.from({length: tables * 4}, (_, i) => view.getFloat32(i * 4, true));
}

// A word holds eight codes and a palette index. Four such words fit one RGBA32UI texel.
export function readWord(bytes, offset, tables, base = 0) {
  const table = bytes[offset];
  if (table >= tables) throw Error("Invalid INT2 palette index");
  return ((base + table) << 16) | bytes[offset + 1] | (bytes[offset + 2] << 8);
}

export function decodeVector(bytes, layout) {
  const values = new Float32Array(layout.size);
  const centers = palette(bytes, layout.tables);
  for (let i = 0; i < values.length; i += 8) {
    const word = readWord(bytes, layout.tables * 16 + i / 8 * 3, layout.tables);
    for (let j = 0; j < Math.min(8, values.length - i); j++)
      values[i + j] = centers[(word >>> 16) * 4 + ((word >>> (2 * j)) & 3)];
  }
  return values;
}

export function encoderTensors(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes.length < 8 || new TextDecoder().decode(bytes.subarray(0, 4)) !== "MCI2") throw Error("Expected MCI2 weights");
  let pos = 8 + new DataView(buffer).getUint32(4, true);
  if (pos > bytes.length) throw Error("Truncated MCI2 header");
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, pos)));
  const tensors = new Map();
  for (const [name, [shape, group, tables, length]] of Object.entries(header)) {
    const layout = describe(shape, group, tables, length);
    if (pos + length > bytes.length) throw Error("Truncated MCI2 tensor " + name);
    tensors.set(name, {...layout, bytes: bytes.subarray(pos, pos + length)});
    pos += length;
  }
  if (pos !== bytes.length) throw Error("Unexpected trailing MCI2 bytes");
  return tensors;
}
