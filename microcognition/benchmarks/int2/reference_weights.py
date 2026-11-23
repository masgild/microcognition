"""Decode packed weights for independent CPU quality checks. Never used by the browser."""
import argparse
import json
import math
import mmap
import struct
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/int2"))
from pack import gguf_entries, string

PERMUTATIONS = np.array(list(permutations(range(4))), dtype=np.uint8)


def chunks(blob, offset, size, group, tables, gpu_stride=None):
    width = 1 + group // 4
    centers = np.frombuffer(blob, "<f4", tables * 4, offset).reshape(-1, 4)
    words = np.frombuffer(blob, "u1", math.ceil(size / group) * width,
                          offset + tables * 16).reshape(-1, width)
    # GPU words hold two quartets, interleaved across four output rows.
    chunk_size = 65536
    if gpu_stride:
        block_groups = 8 * gpu_stride
        chunk_size = max(1, chunk_size // block_groups) * block_groups
    for first in range(0, len(words), chunk_size):
        block = words[first:first + chunk_size]
        if gpu_stride:
            block = block.reshape(-1, gpu_stride, 4, 2, width).swapaxes(1, 2).reshape(-1, width)
        if group == 4:
            word = block[:, 0].astype(np.uint16) | (block[:, 1].astype(np.uint16) << 8)
            indices, codes = word >> 5, PERMUTATIONS[word & 31]
        else:
            indices = block[:, 0]
            codes = ((block[:, 1:, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(-1, 8)
        yield centers[indices[:, None], codes].ravel()[:size - group * first]


def decode_gguf(original, packed, output):
    with original.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as o, packed.open("rb") as pf, mmap.mmap(pf.fileno(), 0, access=mmap.ACCESS_READ) as p:
        _, _, _, original_entries, _ = gguf_entries(o)
        kv, meta, align, entries, start = gguf_entries(p)
        key = string("microcognition.int2.v1") + struct.pack("<I", 8)
        field = meta.index(key)
        hdr = field + len(key)
        length = struct.unpack_from("<Q", meta, hdr)[0]
        layout = json.loads(meta[hdr+8:hdr+8+length])
        metadata = meta[:field] + meta[hdr+8+length:]
        directory, plan, offset = bytearray(), [], 0
        for src, entry in zip(original_entries, entries, strict=True):
            name, dims, kind, _ = src
            shape, group, tables, *order = layout[name]
            if name != entry[0] or len(shape) != len(dims) or any(a > b for a, b in zip(shape, dims)):
                raise ValueError("Incompatible reference tensor " + name)
            dtype = np.dtype({0:"<f4", 1:"<f2", 30:"<u2"}[kind])
            directory.extend(string(name) + struct.pack("<I", len(shape)))
            directory.extend(struct.pack("<" + "Q" * len(shape), *shape) + struct.pack("<IQ", kind, offset))
            size = math.prod(shape)
            plan.append((start + entry[3], size, group, tables, shape[0] // 8 if order == ["gpu"] else None, kind, dtype))
            offset += (size * dtype.itemsize + align - 1) // align * align
        with output.open("xb") as out:
            out.write(b"GGUF" + struct.pack("<IQQ", 3, len(entries), kv - 1) + metadata + directory)
            for pos, size, group, tables, stride, kind, dtype in plan:
                out.write(bytes(-out.tell() % align))
                for values in chunks(p, pos, size, group, tables, stride):
                    if kind == 30:
                        bits = values.view(np.uint32)
                        values = (bits + 32767 + ((bits >> 16) & 1)) >> 16
                    out.write(values.astype(dtype, copy=False).tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["original", "packed", "output"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    decode_gguf(args.original, args.packed, args.output)
