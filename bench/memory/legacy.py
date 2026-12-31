#!/usr/bin/env python3
"""Recover the original nine compilation inputs, with or without a Git checkout."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = "Makefile run.c stream.c stream.h compact.h compact.c model.h kernel.h weights-check.h".split()


def recover(folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        shutil.copyfile(ROOT / name, folder / name)
    subprocess.run(["patch", "-p1", "-F", "0", "-s", "-i", str(HERE / "legacy-191fd0a.patch")],
                   cwd=folder, check=True)
    hashes = "".join(sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n"
                     for f in sorted(folder.iterdir()))
    if hashes != (HERE / "legacy-191fd0a.sha256").read_text():
        raise ValueError("unrecognized source for the historical build")
    print("9 historical inputs match 191fd0a.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="save the sources in a new directory")
    opt = parser.parse_args()
    if opt.directory is None:
        with TemporaryDirectory() as tmp:
            recover(Path(tmp) / "legacy")
    else:
        recover(opt.directory)
