#!/usr/bin/env python3
"""Bound set overlap in the two main input streams, independent of base alignment."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import io

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results/20261230-l1"
LINE, SETS, WAYS = 64, 64, 2
STRIDE, X, W = 10640, 140, 36
RTL = "6106583d7feb38620ae1becbc920b860d9e55fcbd4f7f74961ad95026e9ef6e0"


def cache_sets(base, size):
    return {i % SETS for i in range(base // LINE, (base + size - 1) // LINE + 1)}


def collision(stride, segments, size):
    """A witness suffices to reject an unconditional guarantee. Ignore no byte offset."""
    if size > LINE * SETS:
        return 0, 0, 0
    for offset in range(LINE):
        occupied = set()
        for k in range(segments):
            touched = cache_sets(offset + k * stride, size)
            shared = occupied & touched
            if shared:
                return offset, k, min(shared)
            occupied.update(touched)
    return None


def results():
    # Adding groups or additional rows can only add occupied sets.
    k = next(n - 1 for n in range(1, 77) if collision(STRIDE, 4, n * X))
    if k != 5 or WAYS != 2:
        raise ValueError("unexpected activation geometry")
    for groups, expected in ((14, 8), (76, 3)):
        step = groups * W
        rows = next(n - 1 for n in range(1, 65) if collision(step, n, k * W))
        if rows != expected:
            raise ValueError("unexpected weight row geometry")
        for stream, stride, count, nbytes in (("x", STRIDE, 4, k*X), ("w", step, rows, k*W)):
            if collision(stride, count, nbytes):
                raise ValueError("intra-stream set collision")
            nxt = collision(stride, count, (k+1)*X) if stream == "x" else collision(stride, count+1, nbytes)
            yield dict(width=groups*64, stream=stream, stride=stride, segments=count, bytes_each=nbytes,
                       groups=k, rows=rows, active_bytes=4*k*X+rows*k*W,
                       full_one_row_bytes=groups*(4*X+W), next_alignment=nxt[0],
                       next_segment=nxt[1], next_set=nxt[2])


def report():
    text = io.StringIO()
    rows = list(results())
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def check_rtl(path):
    if sha256(path.read_bytes()).hexdigest() != RTL:
        raise ValueError("different generated CPU netlist")
    module = path.read_text().split("module DataCache (", 1)[1].split("endmodule", 1)[0]
    if not all(s in module for s in ("ways_0_tags [0:63]", "ways_1_tags [0:63]",
                                      "tagsReadCmd_payload = io_cpu_execute_address[11 : 6]")):
        raise ValueError("check ways or set address")
    print("VexRiscv DataCache RTL checked", RTL)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rtl", type=Path)
    parser.add_argument("--emit", action="store_true")
    opt = parser.parse_args()
    if opt.rtl:
        check_rtl(opt.rtl)
    data = report()
    path = DATA / "geometry.csv"
    if opt.emit:
        DATA.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            f.write(data)
    if path.read_bytes() != data.encode():
        raise ValueError("geometry differs")
    print(data, end="")
