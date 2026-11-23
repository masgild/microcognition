"""Prune Qwen3.5-0.8B INT2-v2 vocabulary (248,320 -> 65,536) across GGUF and tokenizer files."""

from __future__ import annotations

import argparse
import json
import mmap
import shutil
import struct
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pack import gguf_entries, string

TARGET_VOCAB = 139776


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


U2B = {v: k for k, v in bytes_to_unicode().items()}


def is_wanted_piece(piece: str) -> bool:
    raw = bytes(U2B[ch] for ch in piece if ch in U2B)
    if len(raw) == 1:
        return True
    # Allow 2-byte UTF-8 prefixes needed to form common punctuation/currency (—, ’, “, ”, …, €).
    if len(raw) == 2 and raw in (b"\xe2\x80", b"\xe2\x82"):
        return True
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    for ch in text:
        cp = ord(ch)
        if cp < 0x0250:
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "N", "Z") and cp < 0x2600:
            continue
        return False
    return True


def build_pruned_vocab(tokenizer_data: dict, target_vocab: int = TARGET_VOCAB):
    vocab: dict[str, int] = tokenizer_data["model"]["vocab"]
    merges: list = tokenizer_data["model"]["merges"]
    added_tokens: list[dict] = tokenizer_data.get("added_tokens", [])
    target_regular = target_vocab - len(added_tokens)

    # 1. Start with all 256 single-byte tokens.
    kept_pieces: set[str] = set()
    for piece in vocab:
        raw = bytes(U2B[ch] for ch in piece if ch in U2B)
        if len(raw) == 1:
            kept_pieces.add(piece)

    # 2. Walk merges in frequency order, keeping BPE-closed wanted pieces up to target_regular.
    kept_merges: list = []
    for merge in merges:
        if isinstance(merge, str):
            a, b = merge.split(" ", 1)
        else:
            a, b = merge
        ab = a + b
        if ab not in vocab:
            continue
        if a in kept_pieces and b in kept_pieces:
            if ab in kept_pieces:
                kept_merges.append(merge)
            elif len(kept_pieces) < target_regular and is_wanted_piece(ab):
                kept_pieces.add(ab)
                kept_merges.append(merge)

    # Sort kept regular pieces by original ID to preserve BPE ordering.
    ordered_regular = sorted(kept_pieces, key=lambda p: vocab[p])
    old_ids: list[int] = [vocab[p] for p in ordered_regular]
    new_vocab: dict[str, int] = {p: idx for idx, p in enumerate(ordered_regular)}
    old_to_new: dict[int, int] = {vocab[p]: idx for idx, p in enumerate(ordered_regular)}

    # Append added_tokens right after regular tokens.
    new_added_tokens: list[dict] = []
    for tok in sorted(added_tokens, key=lambda t: t["id"]):
        new_id = len(old_ids)
        old_id = tok["id"]
        old_ids.append(old_id)
        old_to_new[old_id] = new_id
        new_added_tokens.append({**tok, "id": new_id})

    # Pad to exact target_vocab with -1 (zero-filled dummy rows, matching Qwen3.5's own padding).
    while len(old_ids) < target_vocab:
        old_ids.append(-1)

    return old_ids, old_to_new, new_vocab, kept_merges, new_added_tokens


def pack_gguf_kv(key: str, vtype: int, value) -> bytes:
    out = bytearray(string(key) + struct.pack("<I", vtype))
    if vtype == 8:
        out.extend(string(value))
    elif vtype == 4:
        out.extend(struct.pack("<I", value))
    elif vtype == 9:
        et, items = value
        out.extend(struct.pack("<IQ", et, len(items)))
        if et == 8:
            for s in items:
                out.extend(string(s))
        elif et == 5:
            out.extend(np.asarray(items, dtype="<i4").tobytes())
        else:
            raise ValueError(f"Unsupported array element type {et}")
    else:
        raise ValueError(f"Unsupported KV type {vtype}")
    return bytes(out)


def rewrite_gguf_metadata(blob: mmap.mmap, kv_count: int, old_ids: list[int], old_to_new: dict[int, int], new_merges: list, new_layout: dict) -> bytes:
    blob.seek(24)
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def num(fmt):
        return struct.unpack(fmt, blob.read(struct.calcsize(fmt)))[0]

    def txt():
        return blob.read(num("<Q")).decode()

    def skip(t, n=1):
        if t == 8:
            for _ in range(n):
                blob.seek(num("<Q"), 1)
        elif t == 9:
            et = num("<I")
            skip(et, num("<Q"))
        else:
            blob.seek(sizes[t] * n, 1)

    new_meta = bytearray()
    for _ in range(kv_count):
        entry_start = blob.tell()
        key = txt()
        t = num("<I")
        if key == "tokenizer.ggml.tokens":
            et = num("<I")
            n = num("<Q")
            assert et == 8
            orig_tokens = [txt() for _ in range(n)]
            pruned_tokens = [orig_tokens[oid] if oid >= 0 else f"<|extra_pad_{i}|>" for i, oid in enumerate(old_ids)]
            new_meta.extend(pack_gguf_kv(key, 9, (8, pruned_tokens)))
        elif key == "tokenizer.ggml.token_type":
            et = num("<I")
            n = num("<Q")
            assert et == 5
            orig_types = np.frombuffer(blob.read(n * 4), dtype="<i4")
            pruned_types = np.array([orig_types[oid] if oid >= 0 else 3 for oid in old_ids], dtype="<i4")
            new_meta.extend(pack_gguf_kv(key, 9, (5, pruned_types)))
        elif key == "tokenizer.ggml.merges":
            skip(t)
            merge_strs = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in new_merges]
            new_meta.extend(pack_gguf_kv(key, 9, (8, merge_strs)))
        elif key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"):
            old_val = num("<I")
            new_val = old_to_new.get(old_val, old_val)
            new_meta.extend(pack_gguf_kv(key, 4, new_val))
        elif key == "microcognition.int2.v1":
            skip(t)
            new_meta.extend(pack_gguf_kv(key, 8, json.dumps(new_layout, separators=(",", ":"))))
        else:
            skip(t)
            new_meta.extend(blob[entry_start:blob.tell()])
    return bytes(new_meta)


def prune_vocab(model_dir: Path, target_vocab: int = TARGET_VOCAB):
    tok_path = model_dir / "tokenizer.json"
    cfg_path = model_dir / "tokenizer_config.json"
    gguf_path = model_dir / "qwen.gguf"

    tokenizer_data = json.loads(tok_path.read_text())
    cfg_data = json.loads(cfg_path.read_text())

    old_ids, old_to_new, new_vocab, kept_merges, new_added_tokens = build_pruned_vocab(
        tokenizer_data, target_vocab
    )
    print(f"Vocab pruned: {len(tokenizer_data['model']['vocab'])} -> {len(new_vocab)} regular + {len(new_added_tokens)} added = {len(old_ids)} rows", flush=True)
    print(f"Merges pruned: {len(tokenizer_data['model']['merges'])} -> {len(kept_merges)}", flush=True)

    # Rewrite tokenizer.json
    new_tok_data = {
        **tokenizer_data,
        "added_tokens": new_added_tokens,
        "model": {
            **tokenizer_data["model"],
            "vocab": new_vocab,
            "merges": kept_merges,
        },
    }

    # Rewrite tokenizer_config.json
    new_cfg_data = dict(cfg_data)
    if "added_tokens_decoder" in new_cfg_data:
        new_decoder = {}
        for old_id_str, entry in new_cfg_data["added_tokens_decoder"].items():
            old_id = int(old_id_str)
            if old_id in old_to_new:
                new_decoder[str(old_to_new[old_id])] = entry
        new_cfg_data["added_tokens_decoder"] = new_decoder

    # Rewrite qwen.gguf
    with gguf_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        kv, meta, align, tensors, base = gguf_entries(blob)
        field = string("microcognition.int2.v1") + struct.pack("<I", 8)
        start = meta.index(field) + len(field)
        length, = struct.unpack_from("<Q", meta, start)
        layout = json.loads(meta[start + 8:start + 8 + length])

        te_dims, te_group, te_tables, *te_order = layout["token_embd.weight"]
        assert te_group == 4 and te_order == ["gpu"] and te_dims[0] == 1024, f"Unexpected token_embd layout: {layout['token_embd.weight']}"
        K, old_N = te_dims
        new_N = len(old_ids)
        assert new_N % 4 == 0
        layout["token_embd.weight"] = [[K, new_N], te_group, te_tables, "gpu"]

        new_meta = rewrite_gguf_metadata(blob, kv, old_ids, old_to_new, kept_merges, layout)

        with TemporaryDirectory(dir=model_dir) as tmp:
            tmp_dir = Path(tmp)
            directory = bytearray()
            plan = []
            offset = 0
            for name, dims, kind, pos in tensors:
                if name == "token_embd.weight":
                    prefix_bytes = te_tables * 16
                    stride = K // 8
                    old_bytes = prefix_bytes + old_N * stride * 4
                    raw = blob[base + pos:base + pos + old_bytes]
                    words = np.frombuffer(raw, dtype="<u4", offset=prefix_bytes).reshape(old_N // 4, stride, 4)
                    # Un-interleave (old_N // 4, stride, 4) -> (old_N, stride)
                    uninterleaved = words.transpose(0, 2, 1).reshape(old_N, stride)
                    selected = uninterleaved[old_ids]
                    # Re-interleave (new_N // 4, 4, stride) -> (new_N // 4, stride, 4)
                    reinterleaved = np.ascontiguousarray(selected.reshape(new_N // 4, 4, stride).transpose(0, 2, 1))
                    te_file = tmp_dir / "token_embd.weight"
                    with te_file.open("wb") as out_te:
                        out_te.write(raw[:prefix_bytes])
                        out_te.write(reinterleaved.tobytes())
                    size = te_file.stat().st_size
                    plan.append(te_file)
                else:
                    t_dims, t_group, t_tables, *_ = layout[name]
                    import math
                    size = t_tables * 16 + math.ceil(math.prod(t_dims) / t_group) * (1 + t_group // 4)
                    plan.append((base + pos, size))
                directory.extend(string(name) + struct.pack("<IQIQ", 1, size, kind, offset))
                offset += (size + align - 1) // align * align

            candidate = tmp_dir / "qwen.gguf"
            with candidate.open("wb") as out:
                out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv) + new_meta + directory)
                for item in plan:
                    out.write(bytes(-out.tell() % align))
                    if isinstance(item, Path):
                        with item.open("rb") as part:
                            shutil.copyfileobj(part, out, 1 << 20)
                    else:
                        pos, size = item
                        for i in range(0, size, 1 << 20):
                            out.write(blob[pos + i:pos + min(size, i + (1 << 20))])

            new_size = candidate.stat().st_size
            candidate.replace(gguf_path)

    tok_path.write_text(json.dumps(new_tok_data, ensure_ascii=False, separators=(",", ":")))
    cfg_path.write_text(json.dumps(new_cfg_data, indent=4, ensure_ascii=False) + "\n")
    print(f"Wrote pruned qwen.gguf ({new_size:,} bytes) and tokenizer.json ({tok_path.stat().st_size:,} bytes)", flush=True)


def prune_gguf_to_existing_tokenizer(gguf_path: Path, tok_path: Path, target_vocab: int = TARGET_VOCAB):
    """Prune a full-vocab GPU-layout qwen.gguf to match an already-pruned tokenizer.json."""
    import math

    tok_data = json.loads(tok_path.read_text())
    new_vocab: dict[str, int] = tok_data["model"]["vocab"]
    new_added: list[dict] = tok_data.get("added_tokens", [])
    kept_merges: list = tok_data["model"]["merges"]

    with gguf_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        kv, meta, align, tensors, base = gguf_entries(blob)
        # Extract original tokenizer.ggml.tokens from the GGUF header
        blob.seek(24)
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        def num(fmt): return struct.unpack(fmt, blob.read(struct.calcsize(fmt)))[0]
        def txt(): return blob.read(num("<Q")).decode()
        def skip(t, n=1):
            if t == 8:
                for _ in range(n): blob.seek(num("<Q"), 1)
            elif t == 9:
                et = num("<I"); skip(et, num("<Q"))
            else:
                blob.seek(sizes[t] * n, 1)
        orig_tokens = None
        for _ in range(kv):
            k = txt(); t = num("<I")
            if k == "tokenizer.ggml.tokens":
                et = num("<I"); n = num("<Q")
                orig_tokens = [txt() for _ in range(n)]
                break
            skip(t)
        assert orig_tokens is not None, "Missing tokenizer.ggml.tokens in GGUF"
        orig_index = {piece: idx for idx, piece in enumerate(orig_tokens)}

        new_id_to_piece = {nid: piece for piece, nid in new_vocab.items()}
        for a in new_added:
            new_id_to_piece[a["id"]] = a["content"]
        old_ids = [orig_index[new_id_to_piece[nid]] for nid in range(len(new_id_to_piece))]
        old_to_new = {oid: nid for nid, oid in enumerate(old_ids)}
        while len(old_ids) < target_vocab:
            old_ids.append(-1)

        field = string("microcognition.int2.v1") + struct.pack("<I", 8)
        start = meta.index(field) + len(field)
        length, = struct.unpack_from("<Q", meta, start)
        layout = json.loads(meta[start + 8:start + 8 + length])

        te_dims, te_group, te_tables, *te_order = layout["token_embd.weight"]
        K, old_N = te_dims
        new_N = len(old_ids)
        layout["token_embd.weight"] = [[K, new_N], te_group, te_tables, "gpu"]
        new_meta = rewrite_gguf_metadata(blob, kv, old_ids, old_to_new, kept_merges, layout)

        with TemporaryDirectory(dir=gguf_path.parent) as tmp:
            tmp_dir = Path(tmp)
            directory = bytearray()
            plan = []
            offset = 0
            for name, dims, kind, pos in tensors:
                if name == "token_embd.weight":
                    prefix_bytes = te_tables * 16
                    stride = K // 8
                    old_bytes = prefix_bytes + old_N * stride * 4
                    raw = blob[base + pos:base + pos + old_bytes]
                    words = np.frombuffer(raw, dtype="<u4", offset=prefix_bytes).reshape(old_N // 4, stride, 4)
                    uninterleaved = words.transpose(0, 2, 1).reshape(old_N, stride)
                    selected = uninterleaved[old_ids]
                    reinterleaved = np.ascontiguousarray(selected.reshape(new_N // 4, 4, stride).transpose(0, 2, 1))
                    te_file = tmp_dir / "token_embd.weight"
                    with te_file.open("wb") as out_te:
                        out_te.write(raw[:prefix_bytes])
                        out_te.write(reinterleaved.tobytes())
                    size = te_file.stat().st_size
                    plan.append(te_file)
                else:
                    t_dims, t_group, t_tables, *_ = layout[name]
                    size = t_tables * 16 + math.ceil(math.prod(t_dims) / t_group) * (1 + t_group // 4)
                    plan.append((base + pos, size))
                directory.extend(string(name) + struct.pack("<IQIQ", 1, size, kind, offset))
                offset += (size + align - 1) // align * align

            candidate = tmp_dir / "qwen.gguf"
            with candidate.open("wb") as out:
                out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv) + new_meta + directory)
                for item in plan:
                    out.write(bytes(-out.tell() % align))
                    if isinstance(item, Path):
                        with item.open("rb") as part:
                            shutil.copyfileobj(part, out, 1 << 20)
                    else:
                        pos, size = item
                        for i in range(0, size, 1 << 20):
                            out.write(blob[pos + i:pos + min(size, i + (1 << 20))])
            candidate.replace(gguf_path)


GGML_BLOCK = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    30: (1, 2),     # BF16
}


def decode_q6_k(raw_blocks: np.ndarray) -> np.ndarray:
    """Exact llama.cpp dequantize_row_q6_K: (N_blocks, 210) uint8 -> (N_blocks, 256) float32."""
    n = raw_blocks.shape[0]
    ql = raw_blocks[:, :128]
    qh = raw_blocks[:, 128:192]
    sc = raw_blocks[:, 192:208].view(np.int8).astype(np.float32)
    d = raw_blocks[:, 208:210].copy().view("<f2").astype(np.float32)  # (n, 1)
    out = np.empty((n, 256), dtype=np.float32)
    l_idx = np.arange(32)
    is_idx = l_idx // 16  # 0 for 0..15, 1 for 16..31
    for h in range(2):
        ql_h = ql[:, h * 64:(h + 1) * 64]
        qh_h = qh[:, h * 32:(h + 1) * 32]
        sc_h = sc[:, h * 8:(h + 1) * 8]
        q1 = ((ql_h[:, :32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql_h[:, :32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
        base = h * 128
        out[:, base:base + 32] = d * sc_h[:, is_idx + 0] * q1
        out[:, base + 32:base + 64] = d * sc_h[:, is_idx + 2] * q2
        out[:, base + 64:base + 96] = d * sc_h[:, is_idx + 4] * q3
        out[:, base + 96:base + 128] = d * sc_h[:, is_idx + 6] * q4
    return out


def encode_q4_0_rows(values: np.ndarray) -> bytes:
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


def prune_standard_gguf(
    src_gguf: Path,
    dest_gguf: Path,
    tok_path: Path,
    target_vocab: int = TARGET_VOCAB,
    quantize_embd_q4_0: bool = True,
):
    """Prune token_embd.weight directly in a standard single-quantized GGUF (zero re-quantization)."""
    import math

    tok_data = json.loads(tok_path.read_text())
    new_vocab: dict[str, int] = tok_data["model"]["vocab"]
    new_added: list[dict] = tok_data.get("added_tokens", [])
    kept_merges: list = tok_data["model"]["merges"]

    with src_gguf.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        kv, meta, align, tensors, base = gguf_entries(blob)
        blob.seek(24)
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def num(fmt):
            return struct.unpack(fmt, blob.read(struct.calcsize(fmt)))[0]

        def txt():
            return blob.read(num("<Q")).decode()

        def skip(t, n=1):
            if t == 8:
                for _ in range(n):
                    blob.seek(num("<Q"), 1)
            elif t == 9:
                et = num("<I")
                skip(et, num("<Q"))
            else:
                blob.seek(sizes[t] * n, 1)

        orig_tokens = None
        for _ in range(kv):
            k = txt()
            t = num("<I")
            if k == "tokenizer.ggml.tokens":
                et = num("<I")
                n = num("<Q")
                orig_tokens = [txt() for _ in range(n)]
                break
            skip(t)
        assert orig_tokens is not None, "Missing tokenizer.ggml.tokens in GGUF"
        orig_index = {piece: idx for idx, piece in enumerate(orig_tokens)}

        new_id_to_piece = {nid: piece for piece, nid in new_vocab.items()}
        for a in new_added:
            new_id_to_piece[a["id"]] = a["content"]
        old_ids = [orig_index[new_id_to_piece[nid]] for nid in range(len(new_id_to_piece))]
        old_to_new = {oid: nid for nid, oid in enumerate(old_ids)}
        while len(old_ids) < target_vocab:
            old_ids.append(-1)

        new_meta = rewrite_gguf_metadata(blob, kv, old_ids, old_to_new, kept_merges, {})

        dest_gguf.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest_gguf.parent) as tmp:
            tmp_dir = Path(tmp)
            directory = bytearray()
            plan = []
            offset = 0
            for name, dims, kind, pos in tensors:
                blk_elems, blk_bytes = GGML_BLOCK[kind]
                if name == "token_embd.weight":
                    K, old_N = dims
                    new_N = len(old_ids)
                    assert K % blk_elems == 0
                    row_bytes = (K // blk_elems) * blk_bytes
                    raw = np.frombuffer(blob, dtype=np.uint8, count=old_N * row_bytes, offset=base + pos).reshape(old_N, row_bytes)
                    selected = np.zeros((new_N, row_bytes), dtype=np.uint8)
                    valid_mask = [i for i, oid in enumerate(old_ids) if oid >= 0]
                    valid_oids = [old_ids[i] for i in valid_mask]
                    selected[valid_mask] = raw[valid_oids]
                    del raw
                    te_file = tmp_dir / "token_embd.weight"
                    if quantize_embd_q4_0 and kind == 14:
                        # Convert Q6_K (840 B/row) -> Q4_0 (576 B/row) in chunks for ~31% faster LM head.
                        blocks_per_row = K // 256
                        with te_file.open("wb") as out_te:
                            chunk_rows = 4096
                            for r0 in range(0, new_N, chunk_rows):
                                chunk = selected[r0:r0 + chunk_rows].reshape(-1, 210)
                                floats = decode_q6_k(chunk)
                                out_te.write(encode_q4_0_rows(floats))
                        out_kind = 2
                    else:
                        te_file.write_bytes(selected.tobytes())
                        out_kind = kind
                    new_dims = [K, new_N]
                    size = te_file.stat().st_size
                    plan.append(te_file)
                else:
                    new_dims = dims
                    out_kind = kind
                    size = (math.prod(dims) // blk_elems) * blk_bytes
                    plan.append((base + pos, size))
                directory.extend(string(name) + struct.pack("<I", len(new_dims)))
                directory.extend(struct.pack("<" + "Q" * len(new_dims), *new_dims) + struct.pack("<IQ", out_kind, offset))
                offset += (size + align - 1) // align * align

            candidate = tmp_dir / dest_gguf.name
            with candidate.open("wb") as out:
                out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv) + new_meta + directory)
                for item in plan:
                    out.write(bytes(-out.tell() % align))
                    if isinstance(item, Path):
                        with item.open("rb") as part:
                            shutil.copyfileobj(part, out, 1 << 20)
                    else:
                        pos, size = item
                        for i in range(0, size, 1 << 20):
                            out.write(blob[pos + i:pos + min(size, i + (1 << 20))])
            new_size = candidate.stat().st_size
            candidate.replace(dest_gguf)
    print(f"Wrote clean vocab-pruned GGUF: {dest_gguf} ({new_size:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--vocab-size", type=int, default=TARGET_VOCAB)
    args = parser.parse_args()
    prune_vocab(args.model_dir, args.vocab_size)
