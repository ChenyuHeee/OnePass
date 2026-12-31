#!/usr/bin/env python3
"""Recreate an archived C experiment in a new tree with the recorded source identities."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from public_sources import matches as matches_build_input

from replay import ROOT, STORY, check, digest

DATA=ROOT/"results/onepass"
VARIANTS={"portable":"portable/rv32","packed":"packed","separate":"separate","rv32":"rv32"}


def hashes(file):
    return {n:h for h,n in re.findall(r"^([0-9a-f]{64})  (.+)$",file.read_text(),re.M)}


def source(version,name):
    check(name.startswith(("onepass/","compact.","model.","kernel.","stream.","profile.","weights-",
                           "layout.","run.")) and ".." not in Path(name).parts,"unknown input "+name)
    if version!="rv32" and name in {"onepass/Makefile","onepass/cross.sh","onepass/dot4.h"}:
        if version in ("packed","separate") and name!="onepass/Makefile":
            return DATA/version/Path(name).name
        return DATA/"portable/source"/Path(name).name
    return ROOT/name


def validate_inputs(version):
    ids=hashes(DATA/VARIANTS[version]/"build.txt")
    inputs={name:source(version,name) for name in ids if not name.startswith("/")}
    for name,path in inputs.items():
        check(matches_build_input(path, ids[name]),version+" source "+name)
    return inputs


def stage(version,where):
    files=validate_inputs(version)
    where.mkdir(parents=True,exist_ok=False)
    dst={"packed":"out/packed", "separate":"out/separate-src"}.get(version,"onepass")
    for name,src in list(files.items())+[(str(STORY.relative_to(ROOT)),STORY)]:
        target=where/name.replace("onepass/",dst+"/")
        target.parent.mkdir(parents=True,exist_ok=True)
        copyfile(src,target)
    return f"cd {where} && sh {dst}/cross.sh /absolute/path/to/reference.a7q4c out/capture"


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("kernel",choices=VARIANTS)
    cli.add_argument("directory",type=Path)
    a=cli.parse_args()
    print(stage(a.kernel,a.directory))
