#!/usr/bin/env python3
"""Replay dense decode states. All masks are observers, never fed into subsequent queries."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import platform
import numpy as np

from inputs import CASES, DECODE, budgets
from capture import digest, signature


def states(prefix, path, steps):
    """Native order is prefill batch, layer, token, followed by single-position steps."""
    data = np.fromfile(path, dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("non-finite trace")
    kv = np.empty((24, 2, 2, prefix+steps, 64), np.float32)
    offset = 0
    for pos in range(0, prefix, 8):
        if pos+8 > prefix:
            raise ValueError("expected an integral number of batches")
        end = offset+24*8*256
        kv[:, :, :, pos:pos+8] = data[offset:end].reshape(24, 8, 2, 2, 64).transpose(0, 2, 3, 1, 4)
        offset = end
    for n in range(prefix+1, prefix+steps+1):
        for layer in range(24):
            kv[layer, :, :, n-1] = data[offset:offset+256].reshape(2, 2, 64)
            offset += 256
            end = offset+14*(64+n+64)
            heads = data[offset:end].reshape(2, 7, 64+n+64)
            yield n, layer, kv[layer, 0, :, :n], kv[layer, 1, :, :n], heads
            offset = end
    if offset!=len(data):
        raise ValueError("wrong trace size")


def q4(keys, prefix):
    # Calibrate only on the prefill. New rows use the frozen ranges with clipping.
    x = keys[:, :prefix]
    lo = x.min(axis=1, keepdims=True)
    span = x.max(axis=1, keepdims=True)-lo
    scale = np.where(span>0, span/np.float32(15), np.float32(1))
    codes = np.clip(np.rint((keys-lo)/scale), 0, 15).astype(np.uint8)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    restored = np.empty_like(codes)
    restored[..., ::2] = packed & 15
    restored[..., 1::2] = packed >> 4
    return restored * scale + lo


def softmax(scores):
    scores = scores.astype(np.float64)
    y = np.exp(scores-scores.max(axis=-1, keepdims=True))
    return y/y.sum(axis=-1, keepdims=True)


def top(scores, k):
    # Resolve equal scores by the earlier position.
    ids = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    out = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(out, ids, True, axis=-1)
    return out


def shared(scan, r):
    # Each complete B6 layer block holds four positions for all fourteen queries.
    # Rank by the sum of per-head approximate probability, with equal weight per head.
    n = scan.shape[-1]
    weights = np.pad(softmax(scan).sum(axis=(0, 1)), (0, -n%4))
    chosen = top(weights.reshape(-1, 4).sum(axis=-1), r//4)
    return np.broadcast_to(chosen.repeat(4)[:n], scan.shape)


def union(mask):
    # Little-endian bit positions, stored as a hexadecimal integer per KV head.
    return [format(int.from_bytes(b.tobytes(), "little"), "x")
            for b in np.packbits(mask.any(axis=1), axis=1, bitorder="little")]


def vector(x):
    return " ".join("%.9g"%z for z in x.flat)


def layer_record(n, layer, v, scores, mass, dense, proposed, k):
    chosen = top(np.where(proposed, scores, -np.inf), k)
    oracle = top(scores, k)
    kept = np.sum(mass*chosen, axis=-1)
    y = np.matmul(mass*chosen, v)/kept[..., None]
    return dict(n=n, layer=layer, rows=int(proposed.sum()), peak_hits=int((chosen & top(scores, 1)).sum()),
                recall_hits=int((chosen & oracle).sum()), mass=vector(kept),
                upper=vector(np.sum(mass*oracle, axis=-1)), squared_error="%.12g"%np.sum((y-dense)**2),
                dense_squared="%.12g"%np.sum(dense**2), **dict(zip(("k0","k1","v0","v1"),
                                                               union(proposed)+union(chosen))))


def replay(raw, states_dir, output, name):
    prefix = CASES[name]
    trace = states_dir/(name+".f32")
    if (raw/name/"state.sha256").read_text()!=f"{digest(trace)}  {trace.name}\n":
        raise ValueError("state digest")
    steps = len(signature((raw/name/"capture.txt").read_text())[1])-1
    if not 1 <= steps <= DECODE:
        raise ValueError("missing decode")
    records = {}
    for n, layer, keys, values, heads in states(prefix, trace, steps):
        q, scores, target = heads[..., :64], heads[..., 64:-64], heads[..., -64:]
        # Prove the recorded order and GQA grouping against the unmodified dense path.
        reference = np.matmul(q.astype(np.float64), keys.swapaxes(-2,-1))/8
        if not np.allclose(scores, reference, atol=3e-5, rtol=2e-5):
            raise ValueError(f"score mismatch {name} {n} {layer}")
        mass = softmax(scores)
        dense = np.matmul(mass, values)
        if not np.allclose(dense, target, atol=2e-5, rtol=3e-5):
            raise ValueError(f"PV mismatch {name} {n} {layer}")
        # Float32 Q4 proxy. Reranking uses the original C scores.
        proxy = np.einsum("hqd,htd->hqt", q, q4(keys, prefix), optimize=False)/np.float32(8)
        for r in sorted({r for r, k in budgets(name)}):
            for method, mask in [("rows", top(proxy, r)), ("shared", shared(proxy, r))]:
                for k in [k for count,k in budgets(name) if count==r]:
                    rec = layer_record(n, layer, values, scores, mass, dense, mask, k)
                    records.setdefault((method, r, k), []).append(rec)
    output.mkdir(parents=True, exist_ok=True)
    for (method, r, k), data in records.items():
        with (output/f"{name}-{method}-{r}-{k}.csv").open("x",newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    print(name, steps, "dense decode steps,", len(records), "selection settings", flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, help="capture raw directory")
    p.add_argument("states", type=Path, help="directory with unmodified .f32 files")
    p.add_argument("out", type=Path)
    p.add_argument("--case", choices=list(CASES), action="append")
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out/"version.txt").write_text(
        f"Python {platform.python_version()} NumPy {np.__version__}\n"
        + "".join(f"{digest(f)}  {f.name}\n" for f in
                  (Path(__file__), Path(__file__).with_name("inputs.py"))))
    for name in a.case or CASES:
        replay(a.raw, a.states, a.out, name)


if __name__ == "__main__":
    main()
