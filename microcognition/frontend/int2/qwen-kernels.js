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
export function kernel(header, mode, w = {}, rmsParts = 0) {
  const quartet = w.group === 4;
  const parts = quartet && mode !== "embed" ? w.bounds.length : 0;
  const key = [mode, quartet, parts, rmsParts].join("/");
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
${rmsParts ? `
uniform sampler2D uR;
uniform int uAOff;
uniform int uRow0;
uniform float uEps;
float projectionScale(int row) {
  vec4 sum = vec4(0.0);
  for (int p = 0; p < ${rmsParts}; p++) sum += texelFetch(uR, ivec2(uStride * 2 + p, row), 0);
  return 32.0 * inversesqrt(dot(sum, vec4(1.0)) / float(uStride * 8) + uEps);
}` : ""}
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
vec4 projectGroup(uvec4 w, uvec4 a, int base) {
  vec4 lo = h2lo(a);
  vec4 hi = h2hi(a);
  return vec4(weighted(w.x, lo, hi, base), weighted(w.y, lo, hi, base),
              weighted(w.z, lo, hi, base), weighted(w.w, lo, hi, base));
}
vec4 projectRow(int g, int row, int first, int last) {
  ${rmsParts ? "row += uRow0;" : ""}
  int base = ${base};
  int rowBase = g * uStride;
  int wx0 = rowBase % uWidth;
  int wy = rowBase / uWidth;
  vec4 acc = vec4(0.0);
  int k = first;
  for (; k + 1 < last; k += 2) {
    uvec4 w0 = texelFetch(uW, ivec2(wx0 + k, wy), 0);
    uvec4 a0 = texelFetch(uA, ivec2(${rmsParts ? "uAOff + " : ""}k, row), 0);
    uvec4 w1 = texelFetch(uW, ivec2(wx0 + k + 1, wy), 0);
    uvec4 a1 = texelFetch(uA, ivec2(${rmsParts ? "uAOff + " : ""}k + 1, row), 0);
    acc += projectGroup(w0, a0, base);
    acc += projectGroup(w1, a1, base);
  }
  if (k < last) {
    acc += projectGroup(texelFetch(uW, ivec2(wx0 + k, wy), 0), texelFetch(uA, ivec2(${rmsParts ? "uAOff + " : ""}k, row), 0), base);
  }
  return acc${rmsParts ? " * projectionScale(row)" : ""};
}
${pair ? `uvec4 projectPair(int g, int row0, int row1) {
  int base = ${base};
  int rowBase = g * uStride;
  int wx0 = rowBase % uWidth;
  int wy = rowBase / uWidth;
  vec4 acc0 = vec4(0.0);
  vec4 acc1 = vec4(0.0);
  for (int k = 0; k < uStride; k++) {
    uvec4 w = texelFetch(uW, ivec2(wx0 + k, wy), 0);
    uvec4 a0 = texelFetch(uA, ivec2(k, row0), 0);
    uvec4 a1 = texelFetch(uA, ivec2(k, row1), 0);
    vec4 lo0 = h2lo(a0);
    vec4 hi0 = h2hi(a0);
    vec4 lo1 = h2lo(a1);
    vec4 hi1 = h2hi(a1);
    ${quartet ? `vec4 q0l = quartet(w.x, base); vec4 q0h = quartet(w.x >> 16u, base);
    vec4 q1l = quartet(w.y, base); vec4 q1h = quartet(w.y >> 16u, base);
    vec4 q2l = quartet(w.z, base); vec4 q2h = quartet(w.z >> 16u, base);
    vec4 q3l = quartet(w.w, base); vec4 q3h = quartet(w.w >> 16u, base);` :
      `vec4 p0 = tableOf(w.x); vec4 q0l = four(p0, w.x); vec4 q0h = four(p0, w.x >> 8u);
    vec4 p1 = tableOf(w.y); vec4 q1l = four(p1, w.y); vec4 q1h = four(p1, w.y >> 8u);
    vec4 p2 = tableOf(w.z); vec4 q2l = four(p2, w.z); vec4 q2h = four(p2, w.z >> 8u);
    vec4 p3 = tableOf(w.w); vec4 q3l = four(p3, w.w); vec4 q3h = four(p3, w.w >> 8u);`}
    acc0 += vec4(dot(lo0, q0l) + dot(hi0, q0h), dot(lo0, q1l) + dot(hi0, q1h),
                 dot(lo0, q2l) + dot(hi0, q2h), dot(lo0, q3l) + dot(hi0, q3h));
    acc1 += vec4(dot(lo1, q0l) + dot(hi1, q0h), dot(lo1, q1l) + dot(hi1, q1h),
                 dot(lo1, q2l) + dot(hi1, q2h), dot(lo1, q3l) + dot(hi1, q3h));
  }
  return packH2(acc0, acc1);
}` : ""}
void main() {
  int x = int(gl_FragCoord.x);
  int y = int(gl_FragCoord.y);
  ${head ? `int g = (y % uLogitRows) * uOutWidth + x;
  if (g >= uGroups) { o = vec4(0.0); return; }
  o = projectRow(g, y / uLogitRows, 0, uStride);`
        : pair ? `o = projectPair(x, y * 2, y * 2 + 1);`
          : `int start = (y % uSlices) * uSpan;
  o = projectRow(x - uX0, y / uSlices, start, min(uStride, start + uSpan));`}
}`;
  }
  const shader = header + weights + (quartet ? quartetLookup : "") + body;
  shaders.set(key, shader);
  return shader;
}

function nativeWeightBindings(buffered, folded = false, half = false) {
  const vec = half ? "vec4<f16>" : "vec4<f32>";
  const unpack = half ? "bitcast<vec2<f16>>" : "unpack2x16float";
  if (buffered) return `
@group(0) @binding(${folded ? 3 : 2}) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(${folded ? 4 : 3}) var<storage, read> palettes: array<vec2<u32>>;
fn loadWeight(base: i32, k: i32) -> vec4<u32> { return weights[base + k]; }
fn loadPalette(i: i32, part: i32) -> ${vec} {
  let h = palettes[part * TABLE_WIDTH + i];
  return ${vec}(${unpack}(h.x), ${unpack}(h.y));
}`;
  return `
@group(0) @binding(2) var tW: texture_2d<u32>;
@group(0) @binding(3) var tS: texture_2d<f32>;
fn loadWeight(base: i32, k: i32) -> vec4<u32> {
  return textureLoad(tW, vec2<i32>(base % u.width + k, base / u.width), 0);
}
fn loadPalette(i: i32, part: i32) -> ${vec} { return ${vec}(textureLoad(tS, vec2<i32>(i, part), 0)); }`;
}

function nativeInputs(buffered, folded = false) {
  const activation = [{ name: "uA", kind: "u" }];
  const rms = folded ? [{ name: "uR", kind: "f" }] : [];
  const weights = [{ name: "uW", kind: "u" }, { name: "uS", kind: "f" }];
  return buffered ? { inputs: [...activation, ...rms], buffers: weights } : { inputs: [...activation, ...weights, ...rms] };
}

const normUniforms = [
  { name: "uAOff", type: "int" }, { name: "uRow0", type: "int" }, { name: "uEps", type: "float" }
];

// The residual add stores h2(x * normWeight / 32) and separate squared sums.
// RMSNorm's row scalar commutes with the projection, including a partial sum.
function nativeNorm(parts, buffered) {
  if (!parts) return "";
  return `
@group(0) @binding(${buffered ? 2 : 4}) var tR: texture_2d<f32>;
fn projectionScale(row: i32) -> f32 {
  var sum = vec4<f32>(0.0);
  for (var p = 0; p < ${parts}; p++) {
    sum += textureLoad(tR, vec2<i32>(u.stride * 2 + p, row), 0);
  }
  return 32.0 * inverseSqrt(dot(sum, vec4<f32>(1.0)) / f32(u.stride * 8) + u.eps);
}`;
}

function nativeProjectRow(cacheSize, rmsParts) {
  const offset = rmsParts ? "u.aOff + " : "";
  const activation = k => cacheSize ? `act[${k} - first]` : `textureLoad(tA, vec2<i32>(${offset}${k}, row), 0)`;
  return `
${cacheSize ? `var<workgroup> act: array<vec4<u32>, ${cacheSize}>;
fn cacheActivations(lane: u32, row: i32, first: i32, last: i32) {
  for (var k = first + i32(lane); k < last; k += 64) {
    act[k - first] = textureLoad(tA, vec2<i32>(${offset}k, row), 0);
  }
  workgroupBarrier();
}` : ""}
fn projectGroup(w: vec4<u32>, a: vec4<u32>, part: i32) -> vec4<f32> {
  let lo = lo4(a);
  let hi = hi4(a);
  return vec4<f32>(weighted(w.x, lo, hi, part), weighted(w.y, lo, hi, part),
                   weighted(w.z, lo, hi, part), weighted(w.w, lo, hi, part));
}
fn projectRow(g: i32, row: i32, first: i32, last: i32, part: i32) -> vec4<f32> {
  let rowBase = g * u.stride;
  var acc = vec4<f32>(0.0);
  var k = first;
  for (; k + 1 < last; k += 2) {
    let w0 = loadWeight(rowBase, k);
    let a0 = ${activation("k")};
    let w1 = loadWeight(rowBase, k + 1);
    let a1 = ${activation("k + 1")};
    acc += projectGroup(w0, a0, part);
    acc += projectGroup(w1, a1, part);
  }
  if (k < last) {
    acc += projectGroup(loadWeight(rowBase, k), ${activation("k")}, part);
  }
  return acc${rmsParts ? " * projectionScale(row)" : ""};
}`;
}

function nativePaletteHelpers(quartet, tableWidth, useShared, half = false) {
  const perms = packedPermutations.map(v => `${v}u`).join(", ");
  const vec = half ? "vec4<f16>" : "vec4<f32>";
  const unpack = half ? "bitcast<vec2<f16>>" : "unpack2x16float";
  const palDecl = useShared ? `var<workgroup> pal: array<${vec}, ${tableWidth}>;` : "";
  const palRead = (idx, part) => (useShared ? `pal[${idx}]` : `loadPalette(i32(${idx}), ${part})`);
  return `
${palDecl}
${quartet ? `const PERMS = array<u32, 6>(${perms});` : ""}
fn lo4(v: vec4<u32>) -> ${vec} { return ${vec}(${unpack}(v.x), ${unpack}(v.y)); }
fn hi4(v: vec4<u32>) -> ${vec} { return ${vec}(${unpack}(v.z), ${unpack}(v.w)); }
fn four(p: ${vec}, c: u32) -> ${vec} {
  return ${vec}(p[c & 3u], p[(c >> 2u) & 3u], p[(c >> 4u) & 3u], p[(c >> 6u) & 3u]);
}
${quartet ? `fn quartet(w: u32, part: i32) -> ${vec} {
  let index = w & 31u;
  let bytes = PERMS[index >> 2u];
  let p = ${palRead("(w >> 5u) & 2047u", "part")};
  return four(p, bytes >> ((index & 3u) * 8u));
}
fn weighted(w: u32, lo: ${vec}, hi: ${vec}, part: i32) -> f32 {
  return f32(dot(lo, quartet(w, part))) + f32(dot(hi, quartet(w >> 16u, part)));
}` : `fn weighted(w: u32, lo: ${vec}, hi: ${vec}, part: i32) -> f32 {
  let p = ${palRead("w >> 16u", "0")};
  return f32(dot(lo, four(p, w))) + f32(dot(hi, four(p, w >> 8u)));
}`}`;
}

function nativeHeadSpec(w, logitRows, useShared, cacheSize, outputFormat, rmsParts, half) {
  const quartet = w.group === 4;
  const tableWidth = w.scales.width;
  const key = `native-head/${rmsParts}/${half}/${outputFormat}/${cacheSize}/${quartet}/${tableWidth}/${logitRows}/${useShared}/${w.buffered}`;
  if (shaders.has(key)) return shaders.get(key);
  const preload = useShared ? `
  for (var i = l; i < ${tableWidth}u; i += 64u) {
    pal[i] = loadPalette(i32(i), 0);
  }
  workgroupBarrier();` : "";
  const code = `
${half ? "enable f16;" : ""}
struct U { rect: vec4<u32>, width: i32, stride: i32, groups: i32, logitRows: i32, outWidth: i32${rmsParts ? ", aOff: i32, row0: i32, eps: f32" : ""} }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tA: texture_2d<u32>;
const TABLE_WIDTH: i32 = ${tableWidth};
${nativeWeightBindings(w.buffered, rmsParts, half)}
${nativeNorm(rmsParts, w.buffered)}
@group(0) @binding(${rmsParts ? 5 : 4}) var out0: texture_storage_2d<${outputFormat}, write>;
${nativePaletteHelpers(quartet, tableWidth, useShared, half)}
${nativeProjectRow(cacheSize, rmsParts)}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wid: vec3<u32>) {${preload}
  let g = i32(wid.x) * 64 + i32(l);
  let row = i32(wid.y)${rmsParts ? " + u.row0" : ""};
  ${cacheSize ? "cacheActivations(l, row, 0, u.stride);" : ""}
  let maxG = u.logitRows * u.outWidth;
  if (g >= maxG) { return; }
  let ox = g % u.outWidth;
  let oy = i32(wid.y) * u.logitRows + g / u.outWidth;
  if (g >= u.groups) {
    textureStore(out0, vec2<i32>(ox, oy), vec4<f32>(0.0));
    return;
  }
  let acc = projectRow(g, row, 0, u.stride, 0);
  textureStore(out0, vec2<i32>(ox, oy), acc);
}
`;
  const spec = {
    code,
    ...nativeInputs(w.buffered, rmsParts),
    uniforms: [
      { name: "uWidth", type: "int" },
      { name: "uStride", type: "int" },
      { name: "uGroups", type: "int" },
      { name: "uLogitRows", type: "int" },
      { name: "uOutWidth", type: "int" },
      ...(rmsParts ? normUniforms : []),
    ],
    groups: (rect) => [Math.ceil((rect.width * logitRows) / 64), Math.max(1, Math.ceil(rect.height / logitRows)), 1],
  };
  shaders.set(key, spec);
  return spec;
}

function nativeSplitSpec(w, useShared, cacheSize, outputFormat, rmsParts) {
  const quartet = w.group === 4;
  const tableWidth = w.scales.width;
  const parts = quartet ? w.bounds.length : 0;
  const key = `native-split/${rmsParts}/${outputFormat}/${cacheSize}/${quartet}/${tableWidth}/${parts}/${useShared}/${w.buffered}`;
  if (shaders.has(key)) return shaders.get(key);
  const boundFields = Array.from({ length: parts }, (_, i) => `, b${i}: i32`).join("");
  const partVar = useShared ? "g0" : "g";
  const partExpr = parts
    ? Array.from({ length: parts }, (_, i) => `select(0, 1, ${partVar} >= u.b${i})`).join(" + ")
    : "0";
  const preload = useShared ? `
  let g0 = i32(wid.x) * 64;
  let part = ${partExpr};
  for (var i = l; i < ${tableWidth}u; i += 64u) {
    pal[i] = loadPalette(i32(i), part);
  }
  workgroupBarrier();
  let g = g0 + i32(l);` : `
  let g = i32(wid.x) * 64 + i32(l);
  let part = ${partExpr};`;
  const code = `
struct U { rect: vec4<u32>, width: i32, stride: i32, x0: i32, slices: i32, span: i32${boundFields}${rmsParts ? ", aOff: i32, row0: i32, eps: f32" : ""} }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tA: texture_2d<u32>;
const TABLE_WIDTH: i32 = ${tableWidth};
${nativeWeightBindings(w.buffered, rmsParts)}
${nativeNorm(rmsParts, w.buffered)}
@group(0) @binding(${rmsParts ? 5 : 4}) var out0: texture_storage_2d<${outputFormat}, write>;
${nativePaletteHelpers(quartet, tableWidth, useShared)}
${nativeProjectRow(cacheSize, rmsParts)}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wid: vec3<u32>) {${preload}
  let y = i32(wid.y);
  let row = y / u.slices${rmsParts ? " + u.row0" : ""};
  let start = (y % u.slices) * u.span;
  let last = min(u.stride, start + u.span);
  ${cacheSize ? "cacheActivations(l, row, start, last);" : ""}
  if (g >= i32(u.rect.z)) { return; }
  let acc = projectRow(g, row, start, last, part);
  textureStore(out0, vec2<i32>(u.x0 + g, y), acc);
}
`;
  const spec = {
    code,
    ...nativeInputs(w.buffered, rmsParts),
    uniforms: [
      { name: "uWidth", type: "int" },
      { name: "uStride", type: "int" },
      { name: "uX0", type: "int" },
      { name: "uSlices", type: "int" },
      { name: "uSpan", type: "int" },
      ...Array.from({ length: parts }, (_, i) => ({ name: "uBound" + i, type: "int" })),
      ...(rmsParts ? normUniforms : []),
    ],
    groups: (rect) => [Math.ceil(rect.width / 64), rect.height, 1],
  };
  shaders.set(key, spec);
  return spec;
}

function nativePairSpec(w, useShared) {
  const quartet = w.group === 4;
  const tableWidth = w.scales.width;
  const parts = quartet ? w.bounds.length : 0;
  const key = `native-pair/${quartet}/${tableWidth}/${parts}/${useShared}/${w.buffered}`;
  if (shaders.has(key)) return shaders.get(key);
  const boundFields = Array.from({ length: parts }, (_, i) => `, b${i}: i32`).join("");
  const partVar = useShared ? "g0" : "g";
  const partExpr = parts
    ? Array.from({ length: parts }, (_, i) => `select(0, 1, ${partVar} >= u.b${i})`).join(" + ")
    : "0";
  const palRead = (idx) => (useShared ? `pal[${idx}]` : `loadPalette(i32(${idx}), 0)`);
  const preload = useShared ? `
  let g0 = i32(wid.x) * 64;
  let part = ${partExpr};
  for (var i = l; i < ${tableWidth}u; i += 64u) {
    pal[i] = loadPalette(i32(i), part);
  }
  workgroupBarrier();
  let g = g0 + i32(l);` : `
  let g = i32(wid.x) * 64 + i32(l);
  let part = ${partExpr};`;
  const code = `
struct U { rect: vec4<u32>, width: i32, stride: i32${boundFields} }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tA: texture_2d<u32>;
const TABLE_WIDTH: i32 = ${tableWidth};
${nativeWeightBindings(w.buffered)}
@group(0) @binding(4) var out0: texture_storage_2d<rgba32uint, write>;
${nativePaletteHelpers(quartet, tableWidth, useShared)}
fn packH2(a: vec4<f32>, b: vec4<f32>) -> vec4<u32> {
  let x = clamp(a, vec4<f32>(-65504.0), vec4<f32>(65504.0));
  let z = clamp(b, vec4<f32>(-65504.0), vec4<f32>(65504.0));
  return vec4<u32>(pack2x16float(x.xy), pack2x16float(x.zw), pack2x16float(z.xy), pack2x16float(z.zw));
}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) l: u32, @builtin(workgroup_id) wid: vec3<u32>) {${preload}
  if (g >= i32(u.rect.z)) { return; }
  let y = i32(wid.y);
  let row0 = y * 2;
  let row1 = row0 + 1;
  let rowBase = g * u.stride;
  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  for (var k = 0; k < u.stride; k++) {
    let w = loadWeight(rowBase, k);
    let a0 = textureLoad(tA, vec2<i32>(k, row0), 0);
    let a1 = textureLoad(tA, vec2<i32>(k, row1), 0);
    let lo0 = lo4(a0); let hi0 = hi4(a0);
    let lo1 = lo4(a1); let hi1 = hi4(a1);
    ${quartet ? `let q0l = quartet(w.x, part); let q0h = quartet(w.x >> 16u, part);
    let q1l = quartet(w.y, part); let q1h = quartet(w.y >> 16u, part);
    let q2l = quartet(w.z, part); let q2h = quartet(w.z >> 16u, part);
    let q3l = quartet(w.w, part); let q3h = quartet(w.w >> 16u, part);` :
      `let p0 = ${palRead("w.x >> 16u")}; let q0l = four(p0, w.x); let q0h = four(p0, w.x >> 8u);
    let p1 = ${palRead("w.y >> 16u")}; let q1l = four(p1, w.y); let q1h = four(p1, w.y >> 8u);
    let p2 = ${palRead("w.z >> 16u")}; let q2l = four(p2, w.z); let q2h = four(p2, w.z >> 8u);
    let p3 = ${palRead("w.w >> 16u")}; let q3l = four(p3, w.w); let q3h = four(p3, w.w >> 8u);`}
    acc0 += vec4<f32>(dot(lo0, q0l) + dot(hi0, q0h), dot(lo0, q1l) + dot(hi0, q1h),
                      dot(lo0, q2l) + dot(hi0, q2h), dot(lo0, q3l) + dot(hi0, q3h));
    acc1 += vec4<f32>(dot(lo1, q0l) + dot(hi1, q0h), dot(lo1, q1l) + dot(hi1, q1h),
                      dot(lo1, q2l) + dot(hi1, q2h), dot(lo1, q3l) + dot(hi1, q3h));
  }
  textureStore(out0, vec2<i32>(g, y), packH2(acc0, acc1));
}
`;
  const spec = {
    code,
    ...nativeInputs(w.buffered),
    uniforms: [
      { name: "uWidth", type: "int" },
      { name: "uStride", type: "int" },
      ...Array.from({ length: parts }, (_, i) => ({ name: "uBound" + i, type: "int" })),
    ],
    groups: (rect) => [Math.ceil(rect.width / 64), rect.height, 1],
  };
  shaders.set(key, spec);
  return spec;
}

export function draw(engine, header, mode, w, a, out, rows, x = 0, maxSlices = 1, fold) {
  const slices = Math.min(maxSlices, Math.ceil(w.K / 128));
  const stride = w.K / 8;
  const head = mode === "head", pair = mode === "pair";
  const rmsParts = fold ? (engine.sumsInOne(a) ? 1 : engine.parts) : 0;
  const inputs = { uA: fold ? engine.scaledOf(a) : a, uW: w.quants, uS: w.scales };
  if (fold) inputs.uR = a;
  const normValues = fold ? {
    uAOff: { int: stride * 2 + fold.rmsColumns }, uRow0: { int: fold.row0 }, uEps: engine.config.normEps
  } : {};
  const maxShared = engine.gpu.device?.limits?.maxComputeWorkgroupStorageSize ?? 0;
  // Budget 16 bytes per staged palette entry, enough for the f32 fallback.
  // Reserve workgroup space for activations and stage only small palettes.
  const boundsAligned = w.group !== 4 || w.bounds.every(b => (b & 63) === 0);
  const useShared = w.scales.width <= 256 && w.scales.width * 16 <= maxShared && (head || boundsAligned);
  const span = head ? stride : Math.ceil(stride / slices);
  const available = maxShared - (useShared ? w.scales.width * 16 : 0);
  const cacheSize = span * 16 <= available ? span : 0;
  if (typeof engine.gpu.nativeProgram === "function") {
    if (head && w.scales.height === 1) {
      engine.gpu.run({
        name: "head",
        program: engine.gpu.nativeProgram(nativeHeadSpec(w, engine.logitRows, useShared, cacheSize, out.tex.format, rmsParts, w.halfDot)),
        inputs,
        uniforms: {
          ...normValues, uWidth: { int: w.quants.width }, uStride: { int: stride }, uGroups: { int: w.groups },
          uLogitRows: { int: engine.logitRows }, uOutWidth: { int: out.width },
        },
        output: out,
        rect: { x: 0, y: 0, width: out.width, height: engine.logitRows * rows },
      });
      return 1;
    }
    if (!head) {
      const boundUniforms = Object.fromEntries((w.group === 4 ? w.bounds : []).map((end, i) => ["uBound" + i, { int: end }]));
      if (pair) {
        engine.slicing.set(out.id, { split: 1, stride: 0 });
        return engine.gpu.runAsync({
          name: "matmul",
          program: engine.gpu.nativeProgram(nativePairSpec(w, useShared)),
          inputs,
          uniforms: { ...boundUniforms, uWidth: { int: w.quants.width }, uStride: { int: stride } },
          output: out,
          rect: { x: 0, y: 0, width: w.groups, height: Math.ceil(rows / 2) },
        });
      }
      engine.gpu.run({
        name: "matmul",
        program: engine.gpu.nativeProgram(nativeSplitSpec(w, useShared, cacheSize, out.tex.format, rmsParts)),
        inputs,
        uniforms: {
          ...normValues, ...boundUniforms, uWidth: { int: w.quants.width }, uStride: { int: stride }, uX0: { int: x },
          uSlices: { int: slices }, uSpan: { int: Math.ceil(stride / slices) },
        },
        output: out,
        rect: { x, y: 0, width: w.groups, height: rows * slices },
      });
      return slices;
    }
  }
  const pass = {
    name: head ? "head" : "matmul",
    program: engine.gpu.program(kernel(header, mode, w, rmsParts)),
    inputs,
    uniforms: {
      ...normValues, ...Object.fromEntries((w.group === 4 ? w.bounds : []).map((end, i) => ["uBound" + i, { int: end }])),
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
