#!/usr/bin/env python3
"""Start a pinned A7 driver. Receive its post-exit message without sending progress commands."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
import secrets
import select
import sys
import time

# Only the jobs whose full argument list is fixed here may be started.
DRIVERS = {"initial":"base.sh initial", "combined":"twin.sh combined direct word",
           "cut":"cut.sh cut", "longer":"lanes.sh longer"}


def commands(folder, label, tag):
    if not re.fullmatch(r"/tmp/a7bench\.[0-9A-Za-z]{6}",folder) or not re.fullmatch("[0-9a-f]{12}",tag):
        raise ValueError("invalid session or marker")
    command = DRIVERS[label]
    guard = (f"(cd {folder} && test -r {command.split()[0]} && test ! -e {label}.console && "
             f"test ! -e {label}.rc && mkdir .running)")
    # The driver and all its file descriptors are the same as in uart.py.
    # Only the parent writes the completion record, after driver exit and SD readback.
    start = (f"(cd {folder} || exit 1; {{ sh ./{command}; rc=$?; echo $rc >{label}.rc; "
             f"rmdir .running; }} </dev/null >{label}.console 2>&1; "
             f"printf '\\nA7_DONE%s=%s\\n' {tag} \"$rc\") & echo pid=$!")
    return guard, start


def receive(port, tag, seconds=43200):
    # Block on the host file descriptor. Never send a newline, status request or keepalive.
    stop = time.monotonic()+seconds
    pattern = re.compile(rb"\nA7_DONE"+tag.encode("ascii")+rb"=([0-9]+)\r?\n")
    buf = b""
    while (left := stop-time.monotonic())>0:
        if not select.select([port], [], [], left)[0]:
            break
        piece = port.read(256)
        if not piece:
            raise EOFError("UART closed. Job may still be running.")
        buf = buf[-256:]+piece
        found = pattern.search(buf)
        if found:
            return int(found[1])
    raise TimeoutError("No completion received. Job may still be running.")


def run(board, folder, label):
    tag = secrets.token_hex(6)
    guard, start = commands(folder,label,tag)
    board.cmd(guard)
    reply = board.cmd(start)
    if not re.fullmatch(r"pid=[1-9][0-9]*",reply):
        raise ValueError("unexpected start reply, check the existing job after its estimated finish")
    print(reply, "listening on the Mac for driver exit", flush=True)
    return receive(board.io,tag)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("session",type=Path)
    cli.add_argument("label",choices=DRIVERS)
    cli.add_argument("--port",default=os.environ.get("A7_UART"))
    args = cli.parse_args()
    if not args.port:
        cli.error("set A7_UART or pass --port")
    folder = (args.session/"board-path").read_text().strip()
    result = args.session/(args.label+".passive")
    if result.exists():
        raise FileExistsError(result)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"memory"))
    from uart import Console
    with Console(args.port,0.014) as board:
        rc = run(board,folder,args.label)
    line = f"driver={args.label} rc={rc} host_received_epoch={int(time.time())}"
    with result.open("x") as f:
        f.write(line+"\n")
    print(line)
    raise SystemExit(rc)


if __name__=="__main__":
    main()
