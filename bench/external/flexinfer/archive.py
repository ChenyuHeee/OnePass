#!/usr/bin/env python3
"""Copy only experiment records. Leave checkpoints, code checkouts and tools outside Git."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from analyze import SPECS

DIRECTORIES = ["upstream"]
for _, trace, groups, *_ in SPECS:
    DIRECTORIES.extend([trace,*groups])
DIAGNOSTICS = ["probe","window","full","patched","smol-stream","smol-f16","smol-budget",
               "smol-stream-f16","smol360-budget","qwen-trace","qwen-compatible"]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("--diagnostics",action="store_true",help="include exploratory attempts and failures")
    a = p.parse_args()
    a.raw.mkdir(exist_ok=False, parents=True)
    for label in DIRECTORIES + (DIAGNOSTICS if a.diagnostics else []):
        out = a.raw/label
        out.mkdir()
        for f in (a.work/label).iterdir():
            if f.is_file() and not f.is_symlink() and (
                f.name in {"environment.txt","inputs.sha256"} or
                f.suffix in {".cmd",".rc",".meta",".trace",".stdout",".stderr"}):
                copyfile(f,out/f.name)
    for name in ("cmake","cmake-qwen846","quantize","quantize-smol","quantize-smol360",
                 "convert2","convert-smol","convert-smol360"):
        f = a.work/(name+".txt")
        copyfile(f, a.raw/f.name)
    for name in ("build","matrix","qwen-652","probe-f16"):
        f = a.work/(name+".txt")
        if a.diagnostics and f.is_file():
            copyfile(f,a.raw/f.name)


if __name__ == "__main__":
    main()
