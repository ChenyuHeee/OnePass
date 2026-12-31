#!/usr/bin/env python3
"""Transfer only experiment files over a BusyBox UART. Requires pyserial.

A session is a board-side mktemp directory plus a local directory. The device
name is never saved. Jobs are detached, so no serial connection is necessary
while inference runs. No firmware writes or network service are involved.
"""
import argparse
import base64
import gzip
import hashlib
import os
from pathlib import Path
import re
import secrets
import shlex
import sys
import time

import serial


def sha(data):
    return hashlib.sha256(data).hexdigest()


def name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", value):
        raise ValueError(f"unexpected file name {value!r}")
    return value


class Console:
    def __init__(self, port, delay):
        self.io = serial.Serial(port, 115200, timeout=0.035, exclusive=True)
        self.delay = delay

    def __enter__(self):
        self.io.write(b"\r")
        prompt = self.read(rb"(?:login: ?|# )$", 8)
        if prompt.endswith((b"login: ", b"login:")):
            self.io.write(b"root\r")
            self.read(rb"# $", 8)
        return self

    def __exit__(self, *args):
        self.io.close()

    def send(self, data):
        for i in range(0, len(data), 16):
            self.io.write(data[i:i + 16])
            self.io.flush()
            time.sleep(self.delay)

    def read(self, pattern, limit):
        end = time.monotonic() + limit
        data = bytearray()
        while time.monotonic() < end:
            data.extend(self.io.read(self.io.in_waiting or 1))
            if re.search(pattern, data[-256:]):
                return bytes(data).replace(b"\r", b"")
        raise TimeoutError("No reply marker. Check board and port before retrying.")

    def cmd(self, command, limit=25, check=True):
        tag = secrets.token_hex(5)
        line = (f"printf '\\nBEGIN%s\\n' {tag}; {command}; "
                f"r=$?; printf '\\nEND%s=%s\\n' {tag} \"$r\"\r")
        if len(line) >= 950:
            raise ValueError("UART command too long")
        self.send(line.encode("ascii"))
        data = self.read(rb"\nEND" + tag.encode() + rb"=[0-9]+\r?\n", limit)
        out = data.split(b"\nBEGIN" + tag.encode() + b"\n", 1)
        if len(out) != 2:
            raise ValueError("lost command prefix")
        result, rc = out[1].rsplit(b"\nEND" + tag.encode() + b"=", 1)
        code = int(rc.splitlines()[0])
        if code and check:
            raise RuntimeError(f"board rc={code}: {result[-250:]!r}")
        return result.decode("ascii", errors="replace").strip()

    def push(self, src, dst):
        raw = src.read_bytes()
        compressed = gzip.compress(raw, mtime=0)
        print(f"upload {src.name} bytes={len(raw)} gzip={len(compressed)} sha256={sha(raw)}", flush=True)
        block_size = 6144
        self.cmd(f"test ! -e {dst} && : >upload.gz")
        state = self.cmd("stty -g")
        if not re.fullmatch("[a-fA-F0-9:]+", state):
            raise ValueError("unexpected stty mode")
        try:
            self.cmd("stty -echo")
            for start in range(0, len(compressed), block_size):
                block = compressed[start:start + block_size]
                payload = base64.b64encode(block).decode()
                for attempt in range(4):
                    try:
                        self.cmd(": >part.txt")
                        for i in range(0, len(payload), 512):
                            self.cmd(f"echo {payload[i:i+512]} >>part.txt")
                        self.cmd(f"base64 -d part.txt >part.gz && echo '{sha(block)}  part.gz' | sha256sum -c -")
                        break
                    except (ValueError, RuntimeError):
                        if attempt == 3:
                            raise
                        self.delay *= 1.5
                        print("retry", start, "delay", self.delay, flush=True)
                self.cmd("cat part.gz >>upload.gz")
                print(f"  {start+len(block)}/{len(compressed)}", flush=True)
        finally:
            self.cmd("stty " + state)
        self.cmd(f"gzip -dc upload.gz >upload.dec && echo '{sha(raw)}  upload.dec' | "
                 f"sha256sum -c - && chmod 700 upload.dec && mv upload.dec {dst}")
        self.cmd(": >upload.gz; : >part.gz; : >part.txt")
        print(f"verified {dst}", flush=True)

    def fetch(self, remote, local):
        for attempt in range(4):
            try:
                out = self.cmd(f"sha256sum {remote} && base64 {remote}", 120)
                digest, payload = (out+"\n").split("\n", 1)
                data = base64.b64decode("".join(payload.split()), validate=True)
                if sha(data) != digest.split()[0]:
                    raise ValueError("checksum mismatch")
                break
            except (ValueError, IndexError):
                if attempt == 3:
                    raise
        if local.exists() and sha(local.read_bytes()) != sha(data):
            raise FileExistsError(f"retaining prior file {local}")
        local.write_bytes(data)
        print(sha(data), local.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("--port", default=os.environ.get("A7_UART"))
    p.add_argument("--delay", type=float, default=0.010, help="seconds per 16 bytes")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("init")
    up = sub.add_parser("push")
    up.add_argument("file", type=Path)
    up.add_argument("dest", type=name)
    job = sub.add_parser("start")
    job.add_argument("script", type=name)
    job.add_argument("label", type=name)
    job.add_argument("args", nargs="*", type=name)
    status = sub.add_parser("status")
    status.add_argument("label", type=name)
    get = sub.add_parser("fetch")
    get.add_argument("files", nargs="+", type=name)
    args = p.parse_args()
    if not args.port:
        p.error("specify --port or A7_UART")
    folder = args.session
    state = folder / "board-path"
    if args.action == "init":
        folder.mkdir(parents=True, exist_ok=True)
        if state.exists():
            p.error("session already exists")
    with Console(args.port, args.delay) as c:
        if args.action == "init":
            remote = c.cmd("mktemp -d /tmp/a7bench.XXXXXX")
        else:
            remote = state.read_text().strip()
        if not re.fullmatch(r"/tmp/a7bench\.[a-zA-Z0-9]{6}", remote):
            raise ValueError("unrecognized board workspace")
        if args.action == "init":
            state.write_text(remote + "\n")
            print(remote)
            return
        # Never change the interactive console's working directory after this call.
        c.cmd("a7_prev=$(pwd); cd " + remote)
        try:
            if args.action == "push":
                c.push(args.file, args.dest)
            elif args.action == "start":
                label = args.label
                cmd = shlex.join(["sh", "./" + args.script, label, *args.args])
                c.cmd(f"test -f {args.script} && test ! -e {label}.console && mkdir .running")
                print(c.cmd(f"( {cmd}; rc=$?; echo $rc >{label}.rc; rmdir .running ) "
                            f"</dev/null >{label}.console 2>&1 & echo pid=$!"))
            elif args.action == "status":
                label = args.label
                print(c.cmd(f"tail -n 12 {label}.console; if test -f {label}.rc; then "
                            f"echo rc=$(cat {label}.rc); else echo running; fi"))
            elif args.action == "fetch":
                for item in args.files:
                    c.fetch(item, folder / item)
        finally:
            c.cmd('cd "$a7_prev"')


if __name__ == "__main__":
    main()
