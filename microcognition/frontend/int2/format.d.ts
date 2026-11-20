export interface Layout {shape: number[]; tables: number; size: number}
export function encoderTensors(buffer: ArrayBuffer): Map<string, Layout & {bytes: Uint8Array}>;
export function decodeVector(bytes: Uint8Array, layout: Layout): Float32Array;
export function readWord(bytes: Uint8Array, offset: number, tables: number): number;
export function palette(bytes: Uint8Array, tables: number): Float32Array;
