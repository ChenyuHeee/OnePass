#!/usr/bin/env python3
"""Recover completed runs only. Reconnect after any interruption with the same arguments."""
import argparse
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uart import Console, name, sha


def snapshot(c,session,label):
    # Preserve an exact prefix without ever giving it a final .console name.
    folder = session/"checkpoints"/label
    folder.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder) as work:
        tmp = Path(work)/"in-progress"
        c.fetch(label+".console",tmp)
        data = tmp.read_bytes()
        saved = folder/(sha(data)+".partial")
        if not saved.exists():
            tmp.rename(saved)
        elif saved.read_bytes()!=data:
            raise ValueError(f"checkpoint changed: {saved}")


def check_prefixes(session,label):
    final = (session/(label+".console")).read_bytes()
    prefixes = list((session/"checkpoints"/label).glob("*.partial"))
    for path in prefixes:
        data = path.read_bytes()
        if sha(data)!=path.stem or not final.startswith(data):
            raise ValueError(f"console history does not match: {path}")
    if prefixes:
        print(f"verified {len(prefixes)} console checkpoints for {label}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("label", type=name)
    p.add_argument("--port", default=os.environ.get("A7_UART"))
    p.add_argument("--delay", type=float, default=0.018)
    p.add_argument("--snapshot",action="store_true",help="retain a checked prefix of the running console")
    a = p.parse_args()
    if not a.port:
        p.error("specify --port or A7_UART")
    remote = (a.session / "board-path").read_text().strip()
    if not re.fullmatch(r"/tmp/a7bench\.[a-zA-Z0-9]{6}", remote):
        raise ValueError("unexpected session")
    with Console(a.port, a.delay) as c:
        c.cmd("a7_prev=$(pwd); cd " + remote)
        try:
            label = a.label
            rc = c.cmd(f"if test -f {label}.rc; then cat {label}.rc; else echo running; fi")
            manifest = c.cmd(f"cat {label}.console", 60)
            print(f"{label} status: {rc}", flush=True)
            for expected, file in re.findall(r"^([0-9a-f]{64})  ([a-zA-Z0-9._-]+\.txt)$", manifest, re.M):
                if not file.startswith(label+"-"):
                    raise ValueError(f"unexpected name {file!r}")
                path = a.session / name(file)
                if not path.exists():
                    c.fetch(file, path)
                if sha(path.read_bytes()) != expected:
                    raise ValueError(f"{file}: manifest does not match downloaded bytes")
            if rc != "running":
                for suffix in (".console", ".rc"):
                    c.fetch(label+suffix, a.session/(label+suffix))
                check_prefixes(a.session,label)
                if rc != "0":
                    raise RuntimeError(f"{label} failed. See {label}.console.")
            else:
                print(manifest.splitlines()[-1])
                if a.snapshot:
                    snapshot(c,a.session,label)
        finally:
            c.cmd('cd "$a7_prev"')


if __name__ == "__main__":
    main()
