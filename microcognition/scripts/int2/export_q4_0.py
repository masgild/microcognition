"""Convert a packed INT2-v2 GGUF into a standard Q4_0 GGUF for pure WASM CPU (wllama / llama.cpp)."""

from __future__ import annotations

import argparse
import json
import math
import mmap
import struct
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pack import gguf_entries, string

PERMUTATIONS = np.array(list(permutations(range(4))), dtype=np.uint8)
GGML_TYPE_F32 = 0
GGML_TYPE_Q4_0 = 2


def decode_tensor(blob: mmap.mmap, offset: int, size: int, group: int, tables: int, gpu_stride: int | None) -> np.ndarray:
    width = 1 + group // 4
    centers = np.frombuffer(blob, "<f4", tables * 4, offset).reshape(-1, 4)
    words = np.frombuffer(blob, "u1", math.ceil(size / group) * width, offset + tables * 16).reshape(-1, width)
    if gpu_stride:
        words = words.reshape(-1, gpu_stride, 4, 2, width).swapaxes(1, 2).reshape(-1, width)
    if group == 4:
        word = words[:, 0].astype(np.uint16) | (words[:, 1].astype(np.uint16) << 8)
        indices, codes = word >> 5, PERMUTATIONS[word & 31]
    else:
        indices = words[:, 0]
        codes = ((words[:, 1:, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(-1, 8)
    return centers[indices[:, None], codes].ravel()[:size].astype(np.float32, copy=False)


def encode_q4_0(values: np.ndarray) -> bytes:
    """Standard llama.cpp Q4_0 block encoding (2-byte f16 scale + 16-byte split nibbles per 32 floats)."""
    blocks = values.reshape(-1, 32)
    idx = np.abs(blocks).argmax(axis=1)
    amax = blocks[np.arange(len(blocks)), idx]
    d = (amax / -8.0).astype(np.float32)
    inv_d = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0.0).astype(np.float32)
    q = np.clip(np.floor(blocks * inv_d[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)
    d_f16 = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out = np.empty((len(blocks), 18), dtype=np.uint8)
    out[:, :2] = d_f16
    out[:, 2:] = packed
    return out.tobytes()


def convert_to_q4_0(src_gguf: Path, dest_gguf: Path):
    with src_gguf.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        kv, meta, align, tensors, base = gguf_entries(blob)
        key = string("microcognition.int2.v1") + struct.pack("<I", 8)
        field = meta.index(key)
        hdr = field + len(key)
        length, = struct.unpack_from("<Q", meta, hdr)
        layout = json.loads(meta[hdr + 8:hdr + 8 + length])

        # Strip microcognition.int2.v1 and update general.file_type -> 2 (MOSTLY_Q4_0)
        metadata = meta[:field] + meta[hdr + 8 + length:]
        ft_key = string("general.file_type") + struct.pack("<I", 4)
        if ft_key in metadata:
            ft_pos = metadata.index(ft_key) + len(ft_key)
            metadata = metadata[:ft_pos] + struct.pack("<I", GGML_TYPE_Q4_0) + metadata[ft_pos + 4:]

        directory = bytearray()
        plan = []
        offset = 0
        for name, _, _, pos in tensors:
            shape, group, tables, *order = layout[name]
            size = math.prod(shape)
            use_q4 = len(shape) == 2 and shape[0] % 32 == 0 and not name.endswith(".ssm_conv1d.weight")
            ggml_type = GGML_TYPE_Q4_0 if use_q4 else GGML_TYPE_F32
            nbytes = (size // 32) * 18 if use_q4 else size * 4
            directory.extend(string(name) + struct.pack("<I", len(shape)))
            directory.extend(struct.pack("<" + "Q" * len(shape), *shape) + struct.pack("<IQ", ggml_type, offset))
            plan.append((base + pos, shape, size, group, tables, shape[0] // 8 if order == ["gpu"] else None, use_q4))
            offset += (nbytes + align - 1) // align * align

        dest_gguf.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest_gguf.parent) as tmp:
            candidate = Path(tmp) / dest_gguf.name
            with candidate.open("wb") as out:
                out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv - 1) + metadata + directory)
                for pos, shape, size, group, tables, gpu_stride, use_q4 in plan:
                    out.write(bytes(-out.tell() % align))
                    vals = decode_tensor(blob, pos, size, group, tables, gpu_stride)
                    if use_q4:
                        # Process in row-aligned chunks for low peak RAM
                        chunk_elems = 32 * 65536
                        for i in range(0, size, chunk_elems):
                            out.write(encode_q4_0(vals[i:i + chunk_elems]))
                    else:
                        out.write(vals.astype("<f4", copy=False).tobytes())
            candidate.replace(dest_gguf)
    print(f"Wrote standard Q4_0 GGUF: {dest_gguf} ({dest_gguf.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert_to_q4_0(args.source, args.destination)
