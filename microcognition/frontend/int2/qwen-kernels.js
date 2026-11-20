import { permutationCodes } from "./format.js";

// webgllm compiles the same fragment source to GLSL ES 3 or WGSL compute.
// Each weight fetch serves four output rows. Each palette fetch serves one group of four or eight weights.
const weights = `
uniform highp usampler2D uW;
uniform highp sampler2D uS;
uniform int uStride;
uniform int uWidth;
uvec4 codes(int g, int k) {
  int i = g * uStride + k;
  return texelFetch(uW, ivec2(i % uWidth, i / uWidth), 0);
}
vec4 four(vec4 p, uint c) {
  return vec4(comp(p, int(c & 3u)), comp(p, int((c >> 2u) & 3u)),
              comp(p, int((c >> 4u) & 3u)), comp(p, int((c >> 6u) & 3u)));
}
vec4 tableOf(uint w) { return texelFetch(uS, ivec2(int(w >> 16u), 0), 0); }
`;

// Four permutation bytes per literal, so decoding needs no additional texture read.
const packedPermutations = Array.from({ length: 6 }, (_, i) =>
  permutationCodes.slice(i * 4, i * 4 + 4).reduce((word, byte, j) => word | (byte << (8 * j)), 0) >>> 0);
const quartetLookup = `
vec4 quartet(uint w, int part) {
  uint index = w & 31u;
  uint bytes = index < 12u
    ? (index < 4u ? ${packedPermutations[0]}u : (index < 8u ? ${packedPermutations[1]}u : ${packedPermutations[2]}u))
    : (index < 16u ? ${packedPermutations[3]}u : (index < 20u ? ${packedPermutations[4]}u : ${packedPermutations[5]}u));
  vec4 p = texelFetch(uS, ivec2(int((w >> 5u) & 2047u), part), 0);
  return four(p, bytes >> ((index & 3u) * 8u));
}
`;

const shaders = new Map();
export function kernel(header, mode, w = {}) {
  const quartet = w.group === 4;
  const parts = quartet && mode !== "embed" ? w.bounds.length : 0;
  const key = [mode, quartet, parts].join("/");
  if (shaders.has(key)) return shaders.get(key);
  const boundaries = Array.from({ length: parts }, (_, i) => `(g >= uBound${i} ? 1 : 0)`);
  const base = boundaries.join(" + ") || "0";
  let body;
  if (mode === "embed") {
    body = `
uniform highp usampler2D uIds;
out vec4 o;
void main() {
  int x = int(gl_FragCoord.x);
  int row = int(texelFetch(uIds, ivec2(0, int(gl_FragCoord.y)), 0).x);
  uint w = comp(codes(row / 4, x / 2), row & 3);
  ${quartet ? `o = quartet(w >> uint((x & 1) * 16), 0);` :
        "o = four(tableOf(w), w >> uint((x & 1) * 8));"}
}`;
  } else {
    const pair = mode === "pair";
    const head = mode === "head";
    body = `
uniform highp usampler2D uA;
uniform int uGroups;
uniform int uX0;
uniform int uSlices;
uniform int uSpan;
uniform int uLogitRows;
uniform int uOutWidth;
out ${pair ? "uvec4" : "vec4"} o;
${boundaries.map((_, i) => `uniform int uBound${i};`).join("\n")}
float weighted(uint w, vec4 lo, vec4 hi, int base) {
  ${quartet ? `return dot(lo, quartet(w, base)) + dot(hi, quartet(w >> 16u, base));` :
        "vec4 p = tableOf(w); return dot(lo, four(p, w)) + dot(hi, four(p, w >> 8u));"}
}
vec4 projectRow(int g, int row, int first, int last) {
  int base = ${base};
  vec4 acc = vec4(0.0);
  for (int k = first; k < last; k++) {
    uvec4 w = codes(g, k);
    uvec4 a = texelFetch(uA, ivec2(k, row), 0);
    vec4 lo = h2lo(a);
    vec4 hi = h2hi(a);
    acc += vec4(weighted(w.x, lo, hi, base), weighted(w.y, lo, hi, base),
                weighted(w.z, lo, hi, base), weighted(w.w, lo, hi, base));
  }
  return acc;
}
void main() {
  int x = int(gl_FragCoord.x);
  int y = int(gl_FragCoord.y);
  ${head ? `int g = (y % uLogitRows) * uOutWidth + x;
  if (g >= uGroups) { o = vec4(0.0); return; }
  o = projectRow(g, y / uLogitRows, 0, uStride);`
        : pair ? `o = packH2(projectRow(x, y * 2, 0, uStride), projectRow(x, y * 2 + 1, 0, uStride));`
          : `int start = (y % uSlices) * uSpan;
  o = projectRow(x - uX0, y / uSlices, start, min(uStride, start + uSpan));`}
}`;
  }
  const shader = header + weights + (quartet ? quartetLookup : "") + body;
  shaders.set(key, shader);
  return shader;
}

export function draw(engine, header, mode, w, a, out, rows, x = 0, maxSlices = 1) {
  const slices = Math.min(maxSlices, Math.ceil(w.K / 128));
  const stride = w.K / 8;
  const head = mode === "head", pair = mode === "pair";
  const pass = {
    name: head ? "head" : "matmul",
    program: engine.gpu.program(kernel(header, mode, w)),
    inputs: { uA: a, uW: w.quants, uS: w.scales },
    uniforms: {
      ...Object.fromEntries((w.group === 4 ? w.bounds : []).map((end, i) => ["uBound" + i, { int: end }])),
      uWidth: { int: w.quants.width }, uStride: { int: stride }, uGroups: { int: w.groups },
      uX0: { int: x }, uSlices: { int: slices }, uSpan: { int: Math.ceil(stride / slices) },
      uLogitRows: { int: engine.logitRows }, uOutWidth: { int: out.width }
    },
    output: out,
    rect: {
      x, y: 0, width: head ? out.width : w.groups,
      height: head ? engine.logitRows * rows : pair ? Math.ceil(rows / 2) : rows * slices
    }
  };
  if (pair) {
    engine.slicing.set(out.id, { split: 1, stride: 0 });
    return engine.gpu.runAsync({ ...pass, work: stride * 6, ...engine.glColumnBands() });
  }
  engine.gpu.run(pass);
  return slices;
}
