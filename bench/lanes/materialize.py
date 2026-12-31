#!/usr/bin/env python3
"""Build the interleaved engine from sealed one-pass files, never editing the baseline."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ("compact.c compact.h kernel.h model.h profile.h stream.c stream.h weights-check.h run.c layout.c "
        "onepass/Makefile onepass/check.c onepass/main.c onepass/plan.c onepass/plan.h "
        "onepass/dot4.h onepass/dot4.S").split()


def source(name):
    data = (ROOT / name).read_bytes()
    line = sha256(data).hexdigest() + "  " + name
    if line not in (ROOT / "results/onepass/SHA256SUMS").read_text().splitlines():
        raise ValueError("unrecognized input " + name)
    return data


def diagnostic():
    """Use the release's exact 32-pair arithmetic. Keep all pointers in registers while timed."""
    original = source("onepass/dot4.S").decode()
    head = original[:original.index("    li t4, 10640")]
    head = head[head.index("#if defined"):]
    inner = original[original.index("    li a7,"):original.index("    sw s0, 0(a3)")]
    end = original[original.index("    lw s0, 0(sp)"):]
    text = head + """    lw a4, 4(a1)
    lw a5, 8(a1)
    lw a6, 12(a1)
    lw a1, 0(a1)
""" + inner + """    addi a2, a2, -1
    bnez a2, .Lgroup
    sw s0, 0(a3)
    sw s1, 4(a3)
    sw s2, 8(a3)
    sw s3, 12(a3)
""" + end
    return text.replace("a7_raw_four", "repeat_group")


def stage(path):
    path.mkdir(parents=True, exist_ok=False)
    (path / "onepass").mkdir()
    for name in BASE:
        (path / name).write_bytes(source(name))
    patch = HERE / "grouped.patch"
    targets = re.findall(r"^(?:--- a/|\+\+\+ b/)(.*)$", patch.read_text(), re.M)
    if not targets or not all(name in BASE for name in targets):
        raise ValueError("unexpected target")
    subprocess.run(["patch", "-s", "-p1", "-F", "0", "-i", str(patch)], cwd=path, check=True)
    (path / "repeat.S").write_text(diagnostic())
    (path / "pages.c").write_bytes((HERE / "pages.c").read_bytes())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    stage(p.parse_args().directory)
