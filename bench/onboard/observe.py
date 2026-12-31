#!/usr/bin/env python3
"""One read-only UART observation, outside the per-program timing records. Never launches a run."""
from argparse import ArgumentParser
from pathlib import Path
import os
import re
import sys

from readback import JOBS


def observe(uart, session, label, program):
    remote = (session / "board-path").read_text().strip()
    if program not in JOBS[label] or not re.fullmatch(r"/tmp/a7bench\.[0-9a-zA-Z]{6}", remote):
        raise ValueError("unexpected session or job")
    source = label + "-" + program + ".txt"
    running = label if label in ("sector","word") else program
    result = uart.cmd(
        f"(cd {remote} && date +%s; tail -1 {label}.console; "
        f"if test -e {label}.rc; then echo rc=$(cat {label}.rc); fi; "
        f"if test -f {source}; then tail -1 {source} | cut -c1-130; "
        f"grep -E '^progress |^prefill |^decode |^done |^TOKEN |^exit |failed|mismatch' {source} | tail -4; fi; "
        f"p=$(pidof {running}); if test -r /proc/$p/status; then "
        "grep -E '^(Name|State|VmRSS|VmSwap):' /proc/$p/status; cat /sys/block/mmcblk0/stat; fi; "
        "grep -E 'MemAvailable:|SwapFree:' /proc/meminfo)", limit=45)
    stamp = result.splitlines()[0]
    if not stamp.isdigit():
        raise ValueError("no board timestamp")
    dest = session / "observations"
    dest.mkdir(exist_ok=True)
    with (dest / (stamp + "-" + source)).open("x") as f:
        f.write(result + "\n")
    print(result)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("session", type=Path)
    cli.add_argument("label", choices=sorted(JOBS))
    cli.add_argument("program")
    cli.add_argument("--port", default=os.environ.get("A7_UART"))
    args = cli.parse_args()
    if not args.port:
        cli.error("set A7_UART or pass --port")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "memory"))
    from uart import Console
    with Console(args.port, 0.010) as board:
        observe(board, args.session, args.label, args.program)
