#!/usr/bin/env python3
"""Generate the exact on-board drivers used after the interrupted first session."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256

HERE = Path(__file__).resolve().parent
AFTER = {
    "board.sh": ('    sha256sum "$log"', "log"),
    "matched.sh": ('    checksum "$file"', "file"),
    "deep.sh": ('    sha256sum "$file"', "file"),
    "slots.sh": ('        sha256sum "$file"', "file"),
}
NAMES = (*AFTER,"save.sh","suite.sh","system.sh")


def staged(name):
    if name not in NAMES:
        raise ValueError(f"unknown driver: {name}")
    path = HERE.parent/"slots"/"board.sh" if name=="slots.sh" else HERE/name
    source = path.read_text()
    if name in AFTER:
        marker,var = AFTER[name]
        if source.count(marker+"\n")!=1:
            raise ValueError(f"{name}: changed driver")
        indent = marker[:len(marker)-len(marker.lstrip())]
        # The command is inserted after the driver has printed each file checksum.
        line = indent+'sh ./save.sh log "$'+var+'" || exit 49\n'
        source = source.replace(marker+"\n",marker+"\n"+line)
    return source.encode()


def identity(name):
    return sha256(staged(name)).hexdigest()


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    for name in NAMES:
        (args.out/name).write_bytes(staged(name))
        print(identity(name),name)
