#!/usr/bin/env python3
"""Build the selected twin-row variant and check it on the host, without weights or UART."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/20261230-final"
TWIN = ROOT / "results/20261230-twin/raw/validation"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def file_digest(path):
    digest = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_response(result):
    """Require two complete top-five rows and both full-vocabulary checks."""
    tokens = [line for line in result.splitlines() if line.startswith("TOKEN ")]
    checks = re.findall(r"\blogits=([0-9a-f]{16})\b", result)
    if len(tokens) != 2 or len(checks) != 2:
        raise ValueError("incomplete response")
    for line, expected in zip(tokens, ("13", "1634")):
        if not re.fullmatch(r"TOKEN \d+ top(?: \d+:-?\d+\.\d{4}){5}", line):
            raise ValueError("invalid top-five row")
        _, chosen, _, *pairs = line.split()
        ids = [pair.split(":")[0] for pair in pairs]
        if chosen != expected or ids[0] != chosen or len(set(ids)) != 5:
            raise ValueError("different greedy token or duplicate candidate")
    return tokens, checks


def compare_model(binaries, model):
    """Compare the two builds on this host with one ABI and FP contract."""
    manifest = ROOT / "results/20261226/host/inputs.sha256"
    expected = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    for suffix in ("", ".sums"):
        if file_digest(Path(str(model)+suffix)) != expected["reference.a7q4c"+suffix]:
            raise ValueError("unexpected compact model or sum index")
    prompt = (ROOT / "results/20261226/kv-index/raw/story/prompt.txt").read_text().split()
    if len(prompt)!=64 or not all(word.isdecimal() for word in prompt):
        raise ValueError("expected 64 integer input IDs")

    def output(command):
        result = subprocess.check_output(
            [*command, "--profile", "--new", "2", model, *prompt],
            text=True, stderr=subprocess.STDOUT)
        return parse_response(result)

    b0 = output([binaries / "b6", "--policy", "B0", "--batch", "4", "--ctx", "1024"])
    selected = output([binaries / "a7-qwen-onepass", "--reader", "stock", "--dot", "word"])
    if b0 != selected:
        raise ValueError("same-host top five or vocabulary checks differ")
    print("Same-host B0 / I: 13 1634, both top-five rows and vocabulary checks agree.")


def build(folder, model):
    subprocess.run([sys.executable, "-B", "bench/twin/materialize.py", folder], cwd=ROOT, check=True)
    expected = {name: h for h, name in re.findall(
        r"^([0-9a-f]{64})  (?!/)(\S+)$", (TWIN/"build.txt").read_text(), re.M)}
    found = {f.relative_to(folder).as_posix(): sha256(f.read_bytes()).hexdigest()
             for f in folder.rglob("*") if f.is_file()}
    if len(expected) != 24 or found != expected:
        raise ValueError("source files differ from the recorded twin-row build")
    print(f"{len(found)} source files match the board build.", flush=True)
    subprocess.run(["make", "-C", folder/"onepass", "all", "check", "controls"], check=True)
    exe = folder/"out/onepass/a7-qwen-onepass"
    probe = subprocess.check_output([exe, "--pair-probe"], text=True)
    rows = re.findall(r"^probe width=(\d+) pass=(\d+) mode=(\w+) .* equal=(\d+)$",probe,re.M)
    wanted = {(w, n, mode, "6144") for w in ("896","4864") for n in ("1","2")
              for mode in ("single","twin")}
    if len(rows) != len(wanted) or set(rows) != wanted:
        raise ValueError("incomplete pair comparisons")
    print(f"{len(rows)} row comparisons of 6144 outputs each passed.")
    if model is not None:
        compare_model(exe.parent, model)
    first, last = read_rows(FINAL / "requests.csv")
    if (first["run"],last["run"],last["reader"],last["single"]) != ("initial-B0","combined-I","direct","word"):
        raise ValueError("unexpected endpoint")
    long_run, = read_rows(ROOT / "results/20261230-lanes/long-request.csv")
    for p, g, label, reference in ((64, 2, "I", last), (241, 3, "E", long_run)):
        line = subprocess.check_output([exe,"--plan",str(p),str(g)], stderr=subprocess.STDOUT, text=True)
        plan = dict(re.findall(r"(\w+)=(\d+)",line))
        if (int(plan["prompt"]),int(plan["outputs"]),int(plan["planned"])) != (p,g,int(reference["matrix_bytes"])):
            raise ValueError(f"unexpected request plan for {p} + {g}")
        print(f"{p} + {g}: {plan['planned']} planned matrix bytes, equal to the recorded {label} counter.")


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--keep", type=Path, help="build in a new directory and retain source and host binaries")
    ap.add_argument("--model", type=Path, help="optional local reference.a7q4c with adjacent .sums")
    args=ap.parse_args()
    if args.keep is None:
        with TemporaryDirectory(prefix="onepass-") as tmp:
            build(Path(tmp)/"twin", args.model)
    else:
        if args.keep.exists() or args.keep.is_symlink():
            ap.error("--keep requires a new directory")
        build(args.keep.resolve(), args.model)
        print("Host executable:", args.keep/"out/onepass/a7-qwen-onepass")


if __name__=="__main__":
    main()
