"""Calibrated Qwen 3584 -> 3072 FFN pruning before quartet quantization."""
import argparse
from contextlib import ExitStack
import json
import math
import mmap
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

import numpy as np

from pack import gguf_entries, interleave_gpu_rgba32ui, string
from quartets import pack

WIDTH, KEEP, LAYERS = 3584, 3072, 24
MASK = Path(__file__).with_name("ffn3072-mask.json")
FFN = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)\.weight$")


def mapping(stack, path):
    file = stack.enter_context(path.open("rb"))
    return stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))


def bf16_index(blob):
    _, _, _, tensors, base = gguf_entries(blob)
    return {name: (dims, kind, base + offset) for name, dims, kind, offset in tensors}


def source_rows(blob, entry):
    (cols, rows), kind, offset = entry
    if kind != 30:
        raise ValueError("Expected BF16 source weights")
    return np.frombuffer(blob, "<u2", rows * cols, offset).reshape(rows, cols)


def calibrate(source, imatrix, dest):
    with imatrix.open("rb") as stream:
        def integer():
            return struct.unpack("<i", stream.read(4))[0]
        activation = {}
        for _ in range(integer()):
            name = stream.read(integer()).decode()
            count, size = integer(), integer()
            values = np.frombuffer(stream.read(size * 4), "<f4")
            if name.endswith(".ffn_down.weight"):
                if count < 1 or size != WIDTH or not np.isfinite(values).all():
                    raise ValueError(f"Invalid calibration data for {name}")
                activation[name] = values / count
    removed = []
    with ExitStack() as stack:
        blob = mapping(stack, source)
        index = bf16_index(blob)
        for layer in range(LAYERS):
            name = f"blk.{layer}.ffn_down.weight"
            rows = source_rows(blob, index[name])
            weights = (rows.astype(np.uint32) << 16).view(np.float32)
            # Expected squared output contribution, ignoring cross-channel correlations.
            score = activation[name] * np.einsum("ij,ij->j", weights, weights, dtype=np.float64)
            del rows
            dropped = np.argsort(score, kind="stable")[:WIDTH - KEEP]
            removed.append(sorted(dropped.tolist()))
    dest.write_text(json.dumps(removed, separators=(",", ":")) + "\n")


def build(base_model, dest, source, mask=MASK):
    dropped = json.loads(mask.read_text())
    if len(dropped) != LAYERS:
        raise ValueError("Expected masks for 24 layers")
    indices = []
    for channels in dropped:
        if (len(channels) != WIDTH - KEEP or len(set(channels)) != len(channels)
                or not all(type(i) is int and 0 <= i < WIDTH for i in channels)):
            raise ValueError("Invalid removed channel indices")
        keep = np.ones(WIDTH, bool)
        keep[channels] = False
        indices.append(np.flatnonzero(keep))
    with ExitStack() as stack, TemporaryDirectory(dir=dest.parent) as tmp:
        blob = mapping(stack, base_model)
        teacher = mapping(stack, source)
        index = bf16_index(teacher)
        kv, meta, align, tensors, base = gguf_entries(blob)
        field = string("qwen35.feed_forward_length") + struct.pack("<I", 4)
        original = field + struct.pack("<I", WIDTH)
        if meta.count(original) != 1:
            raise ValueError("Expected Qwen FFN width 3584")
        meta = meta.replace(original, field + struct.pack("<I", KEEP))
        field = string("microcognition.int2.v1") + struct.pack("<I", 8)
        start = meta.index(field) + len(field)
        length, = struct.unpack_from("<Q", meta, start)
        layout = json.loads(meta[start + 8:start + 8 + length])
        directory, plan, offset, changed = bytearray(), [], 0, 0
        for name, _, kind, pos in tensors:
            dims, group, tables, *order = layout[name]
            size = tables * 16 + math.ceil(math.prod(dims) / group) * (1 + group // 4)
            data = (base + pos, size)
            match = FFN.fullmatch(name)
            if match:
                layer = int(match[1])
                down = match[2] == "down"
                if dims != ([WIDTH, 1024] if down else [1024, WIDTH]) or order != ["gpu"] or group != 4:
                    raise ValueError(f"Unexpected layout for {name}")
                cols, rows = dims
                channels = indices[layer]
                dims = [KEEP, rows] if down else [cols, KEEP]
                layout[name][0] = dims
                path = Path(tmp) / name
                if index[name][0] != [cols, rows]:
                    raise ValueError(f"BF16 shape mismatch for {name}")
                raw = source_rows(teacher, index[name])
                selected = raw[:, channels] if down else raw[channels, :]
                result = pack(selected, path, True)
                tables = result["tables"]
                layout[name][2] = tables
                del raw, selected
                interleave_gpu_rgba32ui(path, dims, tables)
                size = path.stat().st_size
                data = path
                changed += 1
                print(f"Pruned {name}", flush=True)
            directory.extend(string(name) + struct.pack("<IQIQ", 1, size, kind, offset))
            plan.append(data)
            offset += (size + align - 1) // align * align
        if changed != 3 * LAYERS:
            raise ValueError("Incomplete FFN set")
        meta = meta[:start] + string(json.dumps(layout, separators=(",", ":"))) + meta[start + 8 + length:]
        candidate = Path(tmp) / "result.gguf"
        with candidate.open("wb") as out:
            out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv) + meta + directory)
            for item in plan:
                out.write(bytes(-out.tell() % align))
                if isinstance(item, Path):
                    out.write(item.read_bytes())
                else:
                    pos, size = item
                    for i in range(0, size, 1 << 20):
                        out.write(blob[pos + i:pos + min(size, i + (1 << 20))])
        candidate.replace(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    cal = commands.add_parser("calibrate")
    for name in ("bf16", "imatrix", "mask"):
        cal.add_argument(name, type=Path)
    make = commands.add_parser("build")
    make.add_argument("base", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--mask", type=Path, default=MASK)
    make.add_argument("--bf16", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "calibrate":
        calibrate(args.bf16, args.imatrix, args.mask)
    else:
        build(args.base, args.output, source=args.bf16, mask=args.mask)
