"""Encode four INT2 palette indices as a permutation, with an 11-bit shared palette selector."""
from itertools import permutations

import numpy as np
from scipy.spatial import cKDTree

BATCH = 131072
PRUNE_RMS = 0.04
MAX_TABLES = 2048
SHIFTS = np.array([0, 2, 4, 6], np.uint8)
PERMUTATION = np.full(256, 255, np.uint8)
for index, lanes in enumerate(permutations(range(4))):
    PERMUTATION[np.sum(np.array(lanes, np.uint8) << SHIFTS)] = index


def partition(ordered):
    # Distinct zero positions must stay exactly zero after codebook fitting.
    zeros = (ordered == 0).sum(axis=1)
    return np.where(zeros, 1 + 4 * (zeros - 1) + (ordered < 0).sum(axis=1), 0)


def fit(rows, count, rng):
    if len(rows) <= count:
        return np.unique(rows, axis=0)
    centers = rows[rng.choice(len(rows), count, replace=False)].copy()
    for _ in range(10):
        labels = cKDTree(centers).query(rows, workers=4)[1]
        sizes = np.bincount(labels, minlength=count)
        used = sizes > 0
        for lane in range(4):
            sums = np.bincount(labels, weights=rows[:, lane], minlength=count)
            centers[used, lane] = sums[used] / sizes[used]
    return np.unique(centers, axis=0)


def pack(values, path, is_bf16=False):
    source = values.reshape(-1)
    size = source.size
    raw = np.pad(source, (0, -size % 4)).reshape(-1, 4) if size % 4 else source.reshape(-1, 4)

    def floats(x):
        return (x.astype(np.uint32) << 16).view(np.float32) if is_bf16 else x.astype(np.float32, copy=False)

    rng = np.random.default_rng(4701)
    sample = floats(raw[rng.choice(len(raw), min(65536, len(raw)), replace=False)])
    threshold = PRUNE_RMS * np.sqrt(np.mean(np.square(sample, dtype=np.float64)))
    sample = np.sort(np.where(np.abs(sample) <= threshold, 0, sample), axis=1)
    labels = partition(sample)
    tables = [np.zeros((1, 4), np.float32)]
    buckets = {}
    for label, count in zip(*np.unique(labels, return_counts=True)):
        # Reserve enough entries for rare zero patterns and one fallback all-zero table.
        budget = 1 + (MAX_TABLES - 16) * int(count) // len(sample)
        centers = fit(sample[labels == label], budget, rng)
        buckets[label] = (sum(map(len, tables)), cKDTree(centers))
        tables.append(centers)
    tables = np.concatenate(tables)
    assert len(tables) <= MAX_TABLES
    error = energy = 0.
    before = pruned = after = 0
    with path.open("wb") as out:
        out.write(tables.astype("<f4").tobytes())
        for first in range(0, len(raw), BATCH):
            x = floats(raw[first:first+BATCH])
            prune = np.abs(x) <= threshold
            target = np.where(prune, 0, x)
            order = np.argsort(target, axis=1, kind="stable")
            ordered = np.take_along_axis(target, order, axis=1)
            labels = partition(ordered)
            ids = np.zeros(len(x), np.uint16)
            for label in np.unique(labels):
                if label in buckets:
                    mask = labels == label
                    base, tree = buckets[label]
                    ids[mask] = base + tree.query(ordered[mask], workers=4)[1]
            code = np.argsort(order, axis=1).astype(np.uint8)
            decoded = np.take_along_axis(tables[ids], code, axis=1)
            if np.any(decoded[prune] != 0):
                raise ValueError("Nonzero value after pruning")
            actual = min(size - first * 4, x.size)
            a, b = x.ravel()[:actual], decoded.ravel()[:actual]
            before += int(np.count_nonzero(a == 0))
            after += int(np.count_nonzero(b == 0))
            pruned += int(np.count_nonzero((np.abs(a) <= threshold) & (a != 0)))
            error += float(np.sum((a-b)**2, dtype=np.float64))
            energy += float(np.sum(a*a, dtype=np.float64))
            byte = np.bitwise_or.reduce(code << SHIFTS, axis=1)
            out.write(((ids << 5) | PERMUTATION[byte]).astype("<u2").tobytes())
    return {"size":size, "group":4, "tables":len(tables), "bytes":path.stat().st_size,
            "sourceZeros":before, "nearZeroPruned":pruned, "decodedZeros":after,
            "relativeSquaredError":error / energy if energy else 0}
