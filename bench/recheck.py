#!/usr/bin/env python3
"""Recompute the public and board evidence from the repository, without model weights or UART."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    p = subprocess.run([sys.executable, "-B", script, *args], cwd=ROOT, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        print(p.stdout, file=sys.stderr, end="")
        p.check_returncode()
    last = p.stdout.strip().splitlines()
    print(f"  {script}  {last[-1] if last else 'OK'}", flush=True)


def sources(artifacts, name, build):
    """Check the materialized inputs too, since the experiments have the same binary names."""
    root = artifacts/name/"source"
    count = 0
    for line in (ROOT/f"results/20261230-{build}/raw/validation/build.txt").read_text().splitlines():
        if len(line)<67 or line[64:66]!="  " or line[66:].startswith("/"):
            continue
        digest, path = line.split("  ",1)
        if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
            continue
        if ".." in Path(path).parts or sha256((root/path).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"{name} source {path}")
        count+=1
    if count<10:
        raise ValueError(f"missing build inputs in {name}")
    print(f"  {name}  {count} materialized sources matched", flush=True)


def check_files(artifacts):
    for name in ("lanes","row","sector","word","twin"):
        sources(artifacts,name,name)
    for variant in ("word","twin"):
        for width in (14,76):
            file = f"rv32-{width}.pc.bz2"
            text = (ROOT/f"results/20261230-{variant}/raw/validation/rv32-{width}.sha256").read_text()
            entries = {p:h for h,p in (row.split() for row in text.splitlines())}
            if sha256((artifacts/variant/"pcs"/file).read_bytes()).hexdigest()!=entries[file]:
                raise ValueError("raw PC trace mismatch "+file)


def checks(artifacts, available=False):
    run("bench/public_sources.py")
    run("bench/memory/legacy.py")
    run("bench/memory/verify.py", "results/20261226")
    run("bench/memory/verify.py", "results/20261226", "--checkpoint")
    for test in ("memory/test_audit", "slots/test_probe", "kv/test_kv", "planner/test_plan"):
        run("bench/" + test + ".py")
    run("tools/test_onepass.py")
    run("onepass/audit.py", *(["--binaries", artifacts/"bin", "--raw-pcs", artifacts/"pcs"]
                               if artifacts else []))
    run("onepass/test_record.py")
    for script, folder, tests in (
        ("onboard/review", "bin", ("onboard/test_review","onboard/test_interrupted")),
        ("l1/verify", "l1", ("l1/test_prediction",)),
        ("handoff/verify", None, ("handoff/test_timeline",)),
        ("lanes/verify", "lanes", ("lanes/test_access",)),
        ("row/verify", "row", ("row/test_row",)),
        ("storage/verify", "storage", ("storage/test_storage","storage/test_walk")),
        ("sector/verify", "sector", ("sector/test_sector",)),
        ("word/verify", "word", ("word/test_word",)),
        ("twin/verify", "twin", ("twin/test_twin",)),
        ("final/verify", "bin", ("final/test_final",)),
    ):
        args = ["--binaries", artifacts/folder] if artifacts and folder else []
        if available:
            name = script.split("/")[0]
            group = {"onboard":"onepass", "storage":"sd"}.get(name,name)
            raw = ROOT/f"results/20261230-{group}/raw"
            if name=="handoff":
                args += ["--session",raw] if (raw/"cut.sd").exists() else ["--reference",raw/"rv32"]
            elif name=="l1":
                args += ["--session",raw] if (raw/"probe.sd").exists() else ["--build",raw/"validation"]
            elif name in ("row", "storage", "sector"):
                event = {"row":"rowfit", "storage":"storage", "sector":"sector"}[name]
                args += ["--preview"] if (raw/(event+".sd")).exists() else ["--build",raw/"validation"]
            else:
                args += ["--preview"]
        run("bench/"+script+".py", *args)
        for test in tests:
            run("bench/"+test+".py")
    run("bench/onboard/observations.py", *(["--available"] if available else []),
        *(["--artifacts",artifacts] if artifacts else []))
    run("bench/onboard/test_observations.py")
    run("bench/onboard/test_quiet.py")
    run("bench/lanes/duration.py", *(["--forecast"] if available and
          not (ROOT/"results/20261230-lanes/long-phases.csv").exists() else []))
    run("bench/lanes/test_duration.py")
    if artifacts:
        check_files(artifacts)
    if not available:
        run("bench/overview.py")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--artifacts",type=Path,help="verify packaged binaries, complete sources and raw PC traces")
    cli.add_argument("--article",action="store_true",help="also check the HTML and figures with Markdown and Node")
    cli.add_argument("--available",action="store_true",
                     help="check completed board groups and offline builds before the whole series is sealed")
    args = cli.parse_args()
    checks(args.artifacts.resolve() if args.artifacts else None, args.available)
    if args.article:
        run("docs/onepass/build.py","--check")
        run("docs/onepass/validate.py")
    if args.available:
        print("Checked the available A7 groups, offline builds and historical controls. Further runs may be pending.")
    else:
        print("Verified the board, offline engine and external comparison tables.")


if __name__=="__main__":
    main()
