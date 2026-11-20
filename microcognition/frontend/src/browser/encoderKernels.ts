import * as tf from "@tensorflow/tfjs";
import type {MathBackendWebGL} from "@tensorflow/tfjs-backend-webgl";
import type {WebGPUBackend} from "@tensorflow/tfjs-backend-webgpu";
import {palette, readWord, type Layout} from "@microcognition/int2/format.js";

export interface PackedMatrix {
  shape: [number, number];
  words: tf.Tensor1D;
  centers: tf.Tensor1D;
}

export function packedMatrix(t: Layout & {bytes: Uint8Array}): PackedMatrix {
  const [rows, width] = t.shape;
  if (t.shape.length !== 2 || width % 8) throw Error("Unsupported INT2 encoder matrix dimensions");
  const words = new Float32Array(rows * width / 8);
  // Every 24-bit group word is exactly representable in a float32 texture as well as GPU storage.
  for (let i = 0; i < words.length; i++)
    words[i] = readWord(t.bytes, 16 * t.tables + 3 * i, t.tables);
  return {shape: [rows, width], words: tf.tensor1d(words), centers: tf.tensor1d(palette(t.bytes, t.tables))};
}

// Gather reads one code per output. Each dense iteration shares the palette index and
// packed word over eight multiply-adds. Only the completed model result is read back.
export function packedOp(m: PackedMatrix, input: tf.Tensor, gather: boolean) {
  const [rows, width] = m.shape;
  const outCols = gather ? width : rows;
  const outputShape = [input.shape[0], outCols];
  const variableNames = ["Words", "Centers", "Input"];
  const inputs = [m.words, m.centers, input];
  let result: tf.TensorInfo;
  if (tf.getBackend() === "webgpu") {
    const size = outputShape[0] * outCols;
    const backend = tf.backend() as WebGPUBackend;
    result = backend.runWebGPUProgram({
      variableNames, outputShape, dispatchLayout: {x: [0, 1]}, dispatch: [Math.ceil(size / 64), 1, 1],
      workgroupSize: [64, 1, 1], size: true, shaderKey: `int2_${gather}_${rows}_${width}`,
      getUserCode: () => `
        fn value(w: u32, lane: u32) -> f32 {
          return Centers[(w >> 16u) * 4u + ((w >> (lane * 2u)) & 3u)];
        }
        fn main(index : i32) {
          if (index >= uniforms.size) { return; }
          let row = index / ${outCols}; let col = index % ${outCols};
          ${gather ? `let w = u32(Words[i32(Input[row]) * ${width/8} + col / 8]);
          setOutputAtIndex(index, value(w, u32(col % 8)));` :
          `var acc = 0.0;
          for (var k = 0; k < ${width/8}; k++) {
            let w = u32(Words[col * ${width/8} + k]);
            for (var lane = 0u; lane < 8u; lane++) {
              acc += value(w, lane) * Input[row * ${width} + k * 8 + i32(lane)];
            }
          }
          setOutputAtIndex(index, acc);`}
        }`
    }, inputs, "float32");
  } else {
    const backend = tf.backend() as MathBackendWebGL;
    result = backend.runWebGLProgram({variableNames, outputShape, userCode: `
      float value(uint w, int lane) {
        return getCenters(int(w >> 16u) * 4 + int((w >> uint(lane * 2)) & 3u));
      }
      void main() {
        ivec2 rc = getOutputCoords();
        ${gather ? `uint w = uint(getWords(int(getInput(rc.x)) * ${width/8} + rc.y / 8));
        setOutput(value(w, rc.y % 8));` :
        `float acc = 0.0;
        for (int k = 0; k < ${width/8}; k++) {
          uint w = uint(getWords(rc.y * ${width/8} + k));
          for (int lane = 0; lane < 8; lane++)
            acc += value(w, lane) * getInput(rc.x, k * 8 + lane);
        }
        setOutput(acc);`}
      }`}, inputs, "float32");
  }
  return tf.engine().makeTensorFromTensorInfo(result);
}
