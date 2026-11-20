// webgllm compiles the same fragment source to GLSL ES 3 or WGSL compute.
// Each weight fetch serves four output rows. Each palette fetch serves eight weights.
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

const shaders = new Map();
export function kernel(header, mode) {
  if (shaders.has(mode)) return shaders.get(mode);
  let body;
  if (mode === "embed") {
    body = `
uniform highp usampler2D uIds;
out vec4 o;
void main() {
  int x = int(gl_FragCoord.x);
  int row = int(texelFetch(uIds, ivec2(0, int(gl_FragCoord.y)), 0).x);
  uint w = comp(codes(row / 4, x / 2), row & 3);
  o = four(tableOf(w), w >> uint((x & 1) * 8));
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
float weighted(uint w, vec4 lo, vec4 hi) {
  vec4 p = tableOf(w);
  return dot(lo, four(p, w)) + dot(hi, four(p, w >> 8u));
}
vec4 projectRow(int g, int row, int first, int last) {
  vec4 acc = vec4(0.0);
  for (int k = first; k < last; k++) {
    uvec4 w = codes(g, k);
    uvec4 a = texelFetch(uA, ivec2(k, row), 0);
    vec4 lo = h2lo(a);
    vec4 hi = h2hi(a);
    acc += vec4(weighted(w.x, lo, hi), weighted(w.y, lo, hi),
                weighted(w.z, lo, hi), weighted(w.w, lo, hi));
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
  const shader = header + weights + body;
  shaders.set(mode, shader);
  return shader;
}

export function draw(engine, header, mode, w, a, out, rows, x = 0, maxSlices = 1) {
  const slices = Math.min(maxSlices, Math.ceil(w.K / 128));
  const stride = w.K / 8;
  const head = mode === "head", pair = mode === "pair";
  const pass = {
    name: head ? "head" : "matmul",
    program: engine.gpu.program(kernel(header, mode)),
    inputs: {uA: a, uW: w.quants, uS: w.scales},
    uniforms: {uWidth: {int: w.quants.width}, uStride: {int: stride}, uGroups: {int: w.groups},
      uX0: {int: x}, uSlices: {int: slices}, uSpan: {int: Math.ceil(stride / slices)},
      uLogitRows: {int: engine.logitRows}, uOutWidth: {int: out.width}},
    output: out,
    rect: {x, y: 0, width: head ? out.width : w.groups,
      height: head ? engine.logitRows * rows : pair ? Math.ceil(rows / 2) : rows * slices}
  };
  if (pair) {
    engine.slicing.set(out.id, {split: 1, stride: 0});
    return engine.gpu.runAsync({...pass, work: stride * 6, ...engine.glColumnBands()});
  }
  engine.gpu.run(pass);
  return slices;
}
