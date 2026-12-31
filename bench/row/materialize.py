#!/usr/bin/env python3
"""Rebuild F from E in a fresh source tree. The sealed comparison stays unchanged."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
LANES = HERE.parent / "lanes"
spec = spec_from_file_location("lanes_build", LANES / "materialize.py")
lanes = module_from_spec(spec)
spec.loader.exec_module(lanes)
BASE = lanes.BASE + ["pages.c", "repeat.S", "onepass/reference.h", "onepass/attention.h"]


def stage(path):
    if sha256((LANES / "grouped.patch").read_bytes()).hexdigest() != \
            "0baa2ed363d0f376b3ae1bb56b495f2efa4aa8ed57cf8958d32ab9451325546c":
        raise ValueError("interleaved upstream changed")
    lanes.stage(path)
    patch = HERE / "row.patch"
    targets = re.findall(r"^(?:--- a/|\+\+\+ b/)(.*)$", patch.read_text(), re.M)
    expected = ["onepass/"+f for f in ("Makefile", "check.c", "main.c", "plan.c", "plan.h") for _ in range(2)]
    if targets != expected:
        raise ValueError("unexpected patch target")
    subprocess.run(["patch", "-s", "-p1", "-F", "0", "-i", str(patch)], cwd=path, check=True)
    for name in ("attention.h", "reference.h"):
        (path / "onepass" / name).write_bytes((HERE / name).read_bytes())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
