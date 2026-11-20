"""Pack pretrained weights using four reconstruction values per group. Requires NumPy."""
import argparse
import hashlib
import json
import math
import mmap
import struct
from pathlib import Path

import numpy as np

GROUP = 8
PRUNE_RMS = 0.06
DEPTH = 7  # Each of the dense and sparse partitions has up to 128 codebooks.
BATCH = 65536


def features(weights):
    ordered = np.sort(weights, axis=1)
    return ordered[:, [0, GROUP // 3, GROUP - 1 - GROUP // 3, GROUP - 1]]


def calibration(sample, threshold):
    """Train a balanced decision tree over group order statistics using weights only."""
    values = features(sample)
    sparse = np.min(np.abs(sample), axis=1) <= threshold
    depth = min(DEPTH, max(0, int(math.log2(max(1, len(sample) // 12)))))
    leaves = 1 << depth
    axes = np.zeros(4 * leaves, np.uint8)
    cuts = np.zeros(4 * leaves, np.float32)
    tables = np.zeros((2 * leaves, 4), np.float32)

    def fit(node, ids, remaining, zero):
        if not len(ids):
            return
        if remaining:
            x = values[ids]
            axis = int(x.var(axis=0).argmax())
            cut = np.median(x[:, axis])
            axes[node], cuts[node] = axis, cut
            left = x[:, axis] <= cut
            fit(node * 2, ids[left], remaining - 1, zero)
            fit(node * 2 + 1, ids[~left], remaining - 1, zero)
            # Unseen branches still need a useful codebook when encoding the full tensor.
            if left.all() or not left.any():
                first = (node * 2 + int(left.all())) << (remaining - 1)
                other = (node * 2 + int(not left.all())) << (remaining - 1)
                width = 1 << (remaining - 1)
                tables[first - 2 * leaves:first - 2 * leaves + width] = tables[other - 2 * leaves]
            return
        x = sample[ids].ravel()
        centers = np.quantile(x, [.08, .35, .65, .92]).astype(np.float32)
        fixed = np.abs(centers).argmin() if zero else -1
        if zero:
            centers[fixed] = 0
        for _ in range(8):
            nearest = np.abs(x[:, None] - centers).argmin(axis=1)
            for j in range(4):
                if j != fixed and (nearest == j).any():
                    centers[j] = x[nearest == j].mean(dtype=np.float64)
        tables[node - 2 * leaves] = np.sort(centers)

    ids = np.arange(len(sample))
    fit(2, ids[~sparse], depth, False)
    fit(3, ids[sparse], depth, True)
    # A rare partition may be absent from the sample (e.g. nearly constant tensors).
    if not sparse.any():
        tables[leaves:] = tables[:leaves]
        tables[leaves:, 0] = 0
        tables[leaves:].sort(axis=1)
    if sparse.all():
        tables[:leaves] = tables[leaves:]
    return depth, axes, cuts, tables


def pack(values, path, is_bf16=False):
    raw = values.reshape(-1)
    size = raw.size
    groups = (size + GROUP - 1) // GROUP
    def rows(indices):
        if raw.size % GROUP:
            padded = np.pad(raw, (0, groups * GROUP - raw.size))
        else:
            padded = raw
        v = padded.reshape(groups, GROUP)[indices]
        if is_bf16:
            return (v.astype(np.uint32) << 16).view(np.float32)
        return v.astype(np.float32, copy=False)
    rng = np.random.default_rng(4701)
    sample = rows(np.sort(rng.choice(groups, min(32768, groups), replace=False)))
    threshold = PRUNE_RMS * float(np.sqrt(np.mean(sample.astype(np.float64) ** 2)))
    depth, axes, cuts, tables = calibration(sample, threshold)
    squared_error = energy = 0.
    before = after = pruned = 0
    with path.open("wb") as stream:
        stream.write(tables.astype("<f4").tobytes())
        for start in range(0, groups, BATCH):
            x = rows(slice(start, start + BATCH))
            zero = np.abs(x) <= threshold
            f = features(x)
            node = 2 + zero.any(axis=1).astype(np.int32)
            batch = np.arange(len(x))
            for _ in range(depth):
                node = node * 2 + (f[batch, axes[node]] > cuts[node])
            index = node - (2 << depth)
            palette = tables[index]
            # Ordered nearest-centroid thresholds avoid a batch x group x four temporary.
            code = np.zeros(x.shape, np.uint8)
            for j in range(3):
                code += x > (palette[:, j:j+1] + palette[:, j+1:j+2]) * .5
            code = np.where(zero, np.abs(palette).argmin(axis=1)[:, None], code).astype(np.uint8)
            reconstructed = np.take_along_axis(palette, code, axis=1)
            if np.any(reconstructed[zero] != 0):
                raise ValueError("Pruning produced a nonzero decoded connection")
            actual = min(size - start * GROUP, x.size)
            a, b = x.ravel()[:actual], reconstructed.ravel()[:actual]
            squared_error += float(np.sum((a-b)**2, dtype=np.float64))
            energy += float(np.sum(a*a, dtype=np.float64))
            before += int(np.count_nonzero(a == 0))
            after += int(np.count_nonzero(b == 0))
            pruned += int(np.count_nonzero((np.abs(a) <= threshold) & (a != 0)))
            quad = code.reshape(len(x), -1, 4)
            packed = quad[:,:,0] | (quad[:,:,1] << 2) | (quad[:,:,2] << 4) | (quad[:,:,3] << 6)
            stream.write(np.column_stack((index.astype(np.uint8), packed)).tobytes())
    return {"size":size, "tables":len(tables), "group":GROUP, "bytes":path.stat().st_size,
            "sourceZeros":before, "nearZeroPruned":pruned, "decodedZeros":after,
            "relativeSquaredError":squared_error/energy if energy else 0}


def string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def gguf_entries(blob):
    if blob[:8] != b"GGUF\x03\x00\x00\x00":
        raise ValueError("Expected GGUF v3")
    count, kv = struct.unpack_from("<QQ", blob, 8)
    blob.seek(24)
    def number(fmt):
        return struct.unpack(fmt, blob.read(struct.calcsize(fmt)))[0]
    def text():
        return blob.read(number("<Q")).decode()
    sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    def skip(t, n=1):
        if t == 8:
            for _ in range(n):
                length = number("<Q")
                blob.seek(length, 1)
        elif t == 9:
            element = number("<I")
            skip(element, number("<Q"))
        else:
            blob.seek(sizes[t] * n, 1)
    alignment = 32
    for _ in range(kv):
        key = text()
        t = number("<I")
        if key == "general.alignment":
            alignment = number("<I")
        else:
            skip(t)
    metadata = blob[24:blob.tell()]
    entries = []
    for _ in range(count):
        name = text()
        dims = [number("<Q") for _ in range(number("<I"))]
        entries.append((name, dims, number("<I"), number("<Q")))
    base = (blob.tell() + alignment - 1) // alignment * alignment
    return kv, metadata, alignment, entries, base


def interleave_gpu_rgba32ui(path, dims, tables):
    """Reorder a 2D group=4 tensor into 4-row RGBA32UI GPU upload layout in-place."""
    K, N = dims
    stride = K // 8
    prefix = tables * 16
    raw = path.read_bytes()
    words = np.frombuffer(raw, dtype="<u4", offset=prefix).reshape(N // 4, 4, stride)
    interleaved = np.ascontiguousarray(words.transpose(0, 2, 1))
    with path.open("wb") as out:
        out.write(raw[:prefix])
        out.write(interleaved.tobytes())


def pack_gguf(src, dest, work, encode=pack, gpu_layout=False):
    with src.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        kv, metadata, align, tensors, base = gguf_entries(blob)
        layout, stats, directory = {}, {}, bytearray()
        offset = 0
        for i, (name, dims, kind, pos) in enumerate(tensors):
            dtype = {0:"<f4", 1:"<f2", 30:"<u2"}[kind]
            data = np.frombuffer(blob, dtype=dtype, count=math.prod(dims), offset=base+pos)
            item = encode(data, work/str(i), kind == 30)
            del data
            stats[name] = item
            is_gpu = (
                gpu_layout
                and item["group"] == 4
                and len(dims) == 2
                and dims[0] % 8 == 0
                and dims[1] % 4 == 0
                and not name.endswith((".attn_q.weight", ".attn_k.weight", ".ssm_in.weight", ".ffn_gate.weight", ".ffn_up.weight"))
            )
            if is_gpu:
                interleave_gpu_rgba32ui(work/str(i), dims, item["tables"])
                layout[name] = [dims, item["group"], item["tables"], "gpu"]
            else:
                layout[name] = [dims, item["group"], item["tables"]]
            directory.extend(string(name) + struct.pack("<IQIQ", 1, item["bytes"], 24, offset))
            offset += (item["bytes"] + align-1) // align * align
            if i % 30 == 0: print(name, flush=True)
        with dest.open("wb") as out:
            out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv+1))
            out.write(metadata + string("microcognition.int2.v1") + struct.pack("<I",8) + string(json.dumps(layout, separators=(",",":"))))
            out.write(directory)
            for i in range(len(tensors)):
                out.write(bytes(-out.tell() % align))
                with (work/str(i)).open("rb") as part:
                    import shutil
                    shutil.copyfileobj(part, out, 1 << 20)
    return stats


def pack_encoder(src, dest, work, encode=pack):
    with src.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        size = struct.unpack_from("<Q", blob)[0]
        header = json.loads(blob[8:8+size])
        layout, stats = {}, {}
        for key, t in header.items():
            if key == "__metadata__" or t["dtype"] != "F32":
                continue  # Integer position IDs are generated by the existing encoder.
            a,b = t["data_offsets"]
            data = np.frombuffer(blob, dtype="<f4", count=(b-a)//4, offset=8+size+a)
            item = encode(data, work/key)
            del data
            layout[key] = [t["shape"], item["group"], item["tables"], item["bytes"]]
            stats[key] = item
        with dest.open("wb") as out:
            h = json.dumps(layout,separators=(",",":")).encode()
            out.write(b"MCI2" + struct.pack("<I",len(h)) + h)
            for key in layout: out.write((work/key).read_bytes())
    return stats


if __name__ == "__main__":
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--quartets", action="store_true", help="Use one palette per four weights")
    parser.add_argument("--gpu-layout", action="store_true", help="Pre-interleave 2D quartet tensors into GPU RGBA32UI upload order")
    args = parser.parse_args()
    encode = pack
    if args.quartets:
        from quartets import pack as encode
    dest = args.destination
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        work=Path(temp)
        if args.source.suffix==".gguf":
            stats=pack_gguf(args.source,work/"artifact",work,encode,gpu_layout=args.gpu_layout)
        else:
            stats=pack_encoder(args.source,work/"artifact",work,encode)
        (work/"artifact").replace(dest)
    dest.with_suffix(".stats.json").write_text(json.dumps(stats,indent=2)+"\n")
