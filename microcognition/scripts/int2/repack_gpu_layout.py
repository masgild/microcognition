"""Convert an existing packed INT2-v2 GGUF to GPU-ready RGBA32UI tensor layout in-place."""
import argparse
import hashlib
import json
import mmap
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

from pack import gguf_entries, string

SKIP_SUFFIXES = (
    ".attn_q.weight",
    ".attn_k.weight",
    ".ssm_in.weight",
    ".ffn_gate.weight",
    ".ffn_up.weight",
)


def repack_gpu_layout(src: Path, dest: Path) -> tuple[int, int, str]:
    converted = 0
    total = 0
    with src.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        kv, metadata, align, tensors, base = gguf_entries(blob)
        # Parse existing microcognition.int2.v1 metadata from the raw metadata bytes.
        layout = None
        pos = 0
        new_meta = bytearray()
        for _ in range(kv):
            start = pos
            klen = struct.unpack_from("<Q", metadata, pos)[0]
            pos += 8
            key = metadata[pos : pos + klen].decode()
            pos += klen
            vtype = struct.unpack_from("<I", metadata, pos)[0]
            pos += 4
            if vtype == 8:
                slen = struct.unpack_from("<Q", metadata, pos)[0]
                pos += 8
                val = metadata[pos : pos + slen].decode()
                pos += slen
                if key == "microcognition.int2.v1":
                    layout = json.loads(val)
                    continue
            elif vtype in (0, 1, 7):
                pos += 1
            elif vtype in (2, 3):
                pos += 2
            elif vtype in (4, 5, 6):
                pos += 4
            elif vtype in (10, 11, 12):
                pos += 8
            elif vtype == 9:
                etype, count = struct.unpack_from("<IQ", metadata, pos)
                pos += 12
                if etype == 8:
                    for _ in range(count):
                        slen = struct.unpack_from("<Q", metadata, pos)[0]
                        pos += 8 + slen
                else:
                    pos += count * {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[etype]
            else:
                raise ValueError(f"Unsupported GGUF metadata type {vtype}")
            new_meta.extend(metadata[start:pos])

        if layout is None:
            raise ValueError("Missing microcognition.int2.v1 metadata in GGUF")

        # Determine exact byte lengths of each tensor from layout.
        new_layout = {}
        directory = bytearray()
        offset = 0
        tensor_plans = []
        for name, dims, kind, tpos in tensors:
            total += 1
            item = layout[name]
            t_dims, group, tables = item[0], item[1], item[2]
            already_gpu = len(item) >= 4 and item[3] == "gpu"
            size = 1
            for d in t_dims:
                size *= d
            byte_len = tables * 16 + ((size + group - 1) // group) * (1 + group // 4)
            eligible = (
                not already_gpu
                and group == 4
                and len(t_dims) == 2
                and t_dims[0] % 8 == 0
                and t_dims[1] % 4 == 0
                and not name.endswith(SKIP_SUFFIXES)
            )
            if eligible or already_gpu:
                new_layout[name] = [t_dims, group, tables, "gpu"]
                if eligible:
                    converted += 1
            else:
                new_layout[name] = [t_dims, group, tables]
            directory.extend(string(name) + struct.pack("<IQIQ", 1, byte_len, 24, offset))
            tensor_plans.append((base + tpos, byte_len, t_dims, tables, eligible))
            offset += (byte_len + align - 1) // align * align

        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            out_path = Path(tmp) / dest.name
            digest = hashlib.sha256()
            with out_path.open("wb") as out:
                header = (
                    b"GGUF"
                    + struct.pack("<IQQ", 3, len(tensors), kv)
                    + bytes(new_meta)
                    + string("microcognition.int2.v1")
                    + struct.pack("<I", 8)
                    + string(json.dumps(new_layout, separators=(",", ":")))
                    + bytes(directory)
                )
                out.write(header)
                digest.update(header)
                pos_out = len(header)
                for src_off, byte_len, t_dims, tables, eligible in tensor_plans:
                    pad = -pos_out % align
                    if pad:
                        zeros = bytes(pad)
                        out.write(zeros)
                        digest.update(zeros)
                        pos_out += pad
                    if eligible:
                        prefix = tables * 16
                        head_bytes = bytes(blob[src_off : src_off + prefix])
                        out.write(head_bytes)
                        digest.update(head_bytes)
                        K, N = t_dims
                        stride = K // 8
                        words = np.frombuffer(blob, dtype="<u4", count=N * stride, offset=src_off + prefix)
                        interleaved = np.ascontiguousarray(words.reshape(N // 4, 4, stride).transpose(0, 2, 1))
                        del words
                        raw_out = interleaved.tobytes()
                        out.write(raw_out)
                        digest.update(raw_out)
                    else:
                        chunk_data = blob[src_off : src_off + byte_len]
                        out.write(chunk_data)
                        digest.update(chunk_data)
                    pos_out += byte_len
            shutil.move(str(out_path), str(dest))
    return converted, total, digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, help="Path to packed INT2-v2 qwen.gguf")
    args = parser.parse_args()
    converted, total, sha = repack_gpu_layout(args.gguf, args.gguf)
    print(f"Converted {converted}/{total} tensors to GPU RGBA32UI layout. size={args.gguf.stat().st_size} sha256={sha}")
