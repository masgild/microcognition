"""Decode packed weights for independent CPU quality checks. Never used by the browser."""
import argparse
import json
import math
import mmap
import shutil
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
    with output.open("xb") as target, original.open("rb") as source:
        shutil.copyfileobj(source, target)
    with packed.open("rb") as pf, output.open("r+b") as of, mmap.mmap(pf.fileno(), 0, access=mmap.ACCESS_READ) as p, mmap.mmap(of.fileno(), 0) as o:
        _, _, _, original_entries, base = gguf_entries(o)
        _, meta, _, entries, start = gguf_entries(p)
        key = string("microcognition.int2.v1") + struct.pack("<I", 8)
        hdr = meta.index(key) + len(key)
        length = struct.unpack_from("<Q", meta, hdr)[0]
        layout = json.loads(meta[hdr+8:hdr+8+length])
        for src, entry in zip(original_entries, entries, strict=True):
            name, dims, kind, off = src
            shape, group, tables, *order = layout[name]
            gpu_stride = shape[0] // 8 if order == ["gpu"] else None
            if name != entry[0] or shape != dims:
                raise ValueError("Incompatible reference tensor " + name)
            dest = np.frombuffer(o, {0:"<f4", 1:"<f2", 30:"<u2"}[kind], math.prod(dims), base+off)
            i = 0
            for values in chunks(p, start+entry[3], len(dest), group, tables, gpu_stride):
                if kind == 30:
                    bits = values.view(np.uint32)
                    values = (bits + 32767 + ((bits >> 16) & 1)) >> 16
                dest[i:i+len(values)] = values
                i += len(values)
            del dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["original", "packed", "output"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    decode_gguf(args.original, args.packed, args.output)
