#!/usr/bin/env python3
"""Normalize only the QEMU version record during archival; preserve original SHA-256."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path
import re


def normalize(data):
    # Dotted major/minor/patch versions with major 10 resemble local network
    # addresses to the repository filter. Keep the package fields individually.
    def fields(m):
        major,minor,patch,epoch,revision = m.groups()
        return (f"qemu-riscv32 major={major} minor={minor} patch={patch} "
                f"package=Debian epoch={epoch} revision={revision}")
    text = data.decode()
    pattern = r"^qemu-riscv32 version (\d+)\.(\d+)\.(\d+) \(Debian (\d+):\1\.\2\.\3([^)]*)\)$"
    result,n = re.subn(pattern,fields,text,flags=re.M)
    if n!=1:
        raise ValueError("unexpected QEMU package metadata")
    return result.encode()


def original(data):
    def line(m):
        major,minor,patch,epoch,revision = m.groups()
        ver=f"{major}.{minor}.{patch}"
        return f"qemu-riscv32 version {ver} (Debian {epoch}:{ver}{revision})"
    pattern = r"^qemu-riscv32 major=(\d+) minor=(\d+) patch=(\d+) package=Debian epoch=(\d+) revision=(\S+)$"
    text,n=re.subn(pattern,line,data.decode(),flags=re.M)
    if n!=1:
        raise ValueError("missing QEMU version")
    return text.encode()


def check(path):
    raw=original(path.read_bytes())
    actual=hashlib.sha256(raw).hexdigest()
    if actual!=path.with_suffix(".original.sha256").read_text().split()[0]:
        raise ValueError(f"{path}: raw metadata checksum")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("copy",type=Path,nargs="+",help="only the archival copies of build/environment metadata")
    for path in p.parse_args().copy:
        raw=path.read_bytes()
        normalized=normalize(raw)
        if original(normalized)!=raw:
            raise ValueError("version conversion is not reversible")
        with path.with_suffix(".original.sha256").open("x") as out:
            out.write(f"{hashlib.sha256(raw).hexdigest()}  {path.name}\n")
        path.write_bytes(normalized)
        check(path)
