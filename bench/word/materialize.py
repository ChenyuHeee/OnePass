#!/usr/bin/env python3
"""Stage the word-dot variant from the verified sector-aware source in a fresh directory."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
SECTOR=HERE.parent/"sector"
spec=spec_from_file_location("sector_source",SECTOR/"materialize.py")
sector=module_from_spec(spec)
spec.loader.exec_module(sector)
BASE=sector.BASE+["onepass/word.h","onepass/count.c"]


def stage(folder):
    if sha256((SECTOR/"sector.patch").read_bytes()).hexdigest()!= \
            "99bdb742f3e9e7081fe1059d7c2d60b8fe7242eb68341187b7e24160c2e00c91":
        raise ValueError("unexpected reader baseline")
    patch=HERE/"word.patch"
    paths=re.findall(r"^(?:--- a/|\+\+\+ b/)(.*)$",patch.read_text(),re.M)
    if paths!=[p for p in ("kernel.h","onepass/check.c","onepass/main.c","onepass/Makefile") for _ in range(2)]:
        raise ValueError("word-dot patch paths")
    sector.stage(folder)
    subprocess.run(["patch","-s","-p1","-F","0","-i",str(patch)],cwd=folder,check=True)
    for name in ("word.h","count.c"):
        (folder/"onepass"/name).write_bytes((HERE/name).read_bytes())


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("new_folder",type=Path)
    stage(cli.parse_args().new_folder)
