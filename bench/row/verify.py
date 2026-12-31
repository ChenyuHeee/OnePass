#!/usr/bin/env python3
"""Check the two-record engine against chronological FP32 outputs and the original byte plan."""
from argparse import ArgumentParser
from decimal import Decimal as D
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys

import materialize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/20261230-row"
sys.path.insert(0, str(HERE.parent / "onboard"))
import review as r
from replay import MODEL, STORY, check, control, digest, fields, onepass
from stage import hashes
from bounds import as_csv

spec = spec_from_file_location("handoff", HERE.parent / "handoff/verify.py")
handoff = module_from_spec(spec)
spec.loader.exec_module(handoff)
CUT = handoff.DATA / "raw/rv32"


def shape(raw):
    check(r.single(raw, "rows") == {"bytes": "2048", "records": "2", "score_bytes": "57344",
          "scratch_offset": "0", "slots": "0,2048"}, "row geometry")
    check(int(r.single(raw, "ready")["estimate"]) <= (80<<20), "reserve")


def offline(folder, binaries=None):
    b = hashes(folder / "build.txt")
    with TemporaryDirectory() as d:
        stage = Path(d) / "src"
        materialize.stage(stage)
        for name in materialize.BASE:
            check(digest(stage / name) == b[name], "staged source " + name)
    check((b["/in/model.a7q4c"], b["/in/model.a7q4c.sums"]) == MODEL and
          b["/in/prompt.txt"] == digest(STORY) and b["/in/cut.ids"] == digest(CUT / "cut.ids"), "RV32 inputs")
    for name in ("check", "a7-qwen-onepass"):
        sha = b["/out/bin/" + name]
        if name != "check":
            check(sha + "  " + "row" in
                  (HERE / "row.sh").read_text(), "pinned " + name)
        if binaries:
            check(digest(binaries / name) == sha, name)
    expected = ("1024 bitwise dot comparisons passed, including zero and fallback scales\n"
                "68 bitwise attention comparisons, 60928 output floats\n"
                "524800 layouts, 3072 complete matrix walks, max unused 11968 bytes\n")
    for label in ("qemu", "sanitize"):
        check((folder / (label+"-check.txt")).read_text() == expected, label + " check")
    for label, name, n, g in (("qemu","story",64,2), ("qemu","cut",241,3),
                              ("sanitize","story",64,2), ("sanitize","tail",5,2)):
        log = (folder / f"{label}-{name}.txt").read_text()
        if label == "qemu":
            base = r.pair.OLD if n == 64 else CUT / "b6.txt"
        else:
            base = ROOT / f"results/20261230-l1/raw/validation/sanitize-{name}-original.txt"
        reference = control(base.read_text())
        vector = (CUT / "cut.ids" if n == 241 else STORY).read_text().split()[:n]
        expect = " ".join(["args","--profile","--new",str(g),"model.a7q4c",*vector])
        check(log.splitlines()[0] == expect and log.endswith("exit rc=0\n") and
              not re.search(r"runtime error:|Sanitizer|SUMMARY:", log) and
              int(r.single(log, "done")["generated"]) == g, "incomplete " + label + " " + name)
        shape(log)
        onepass(log, n, g)
        check(control(log) == reference and list(map(len,reference)) == [g,g], "control " + name)
    return b


def board(folder, b):
    name, files = r.check_archive("rowfit", folder)
    console, receipt = folder / "rowfit.console", folder / "rowfit.sd"
    ids = {"row": b["/out/bin/a7-qwen-onepass"], "row.sh": digest(HERE / "row.sh"),
           "prompt.txt": digest(STORY), files[0]: digest(folder / files[0])}
    check(hashes(console) == hashes(receipt) == ids and receipt.read_text().splitlines()[0] == "archive=" + name
          and console.read_text().splitlines()[-1] == "row complete rowfit", "board inputs or SD copies")
    raw = (folder / files[0]).read_text()
    case = r.single(raw, "case")
    check(case["program"] == "row" and case["swappiness"] == "60" and case["readahead_kib"] == "128"
          and re.search(r"\nexit rc=0 epoch=\d+\n\Z", raw), "launch settings and exit")
    check(raw.splitlines()[1] == "args " + r.pair.ARGS["new"] and control(raw) == r.REFERENCE and
          r.single(raw, "done")["generated"] == "2", "story inputs or scores")
    shape(raw)
    onepass(raw, 64, 2)
    run, phases, layers = r.profile(raw, "rowfit-F", "row")
    check(run["matrix_bytes"] == r.TOTAL["new"], "logical bytes")
    before = []
    for label in ("early", "late"):
        old = (ROOT / "results/20261230-lanes/raw" / (label+"-lanes.txt")).read_text()
        item = r.profile(old, label+"-E", "lanes")[0]
        check(int(item["end_epoch"]) <= int(run["start_epoch"]) and control(old) == control(raw)
              and item["matrix_bytes"] == run["matrix_bytes"], "baseline "+label)
        before.append(item)
    effects = []
    for ref in before:
        for key in ("first_s", "body_s", "total_s", "decode_s", "mmc_mib", "peak_rss_mib"):
            x, y = D(ref[key]), D(run[key])
            effects.append(dict(baseline=ref["run"], variant=run["run"], metric=key, before=x,
                                after=y, saved=x-y, reduction_pct=f"{100*(x-y)/x:.5f}"))
    return {"story.csv": as_csv([*before, run]), "phases.csv": as_csv(phases), "layers.csv": as_csv(layers),
            "comparisons.csv": as_csv(effects)}


def main():
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build", type=Path, help="verify a directory of offline logs only")
    mode.add_argument("--session", type=Path, help="check new retrieved board files against the same pinned build")
    mode.add_argument("--preview", action="store_true", help="print the finished subset, do not write")
    mode.add_argument("--emit", action="store_true", help="write missing CSVs, refuse to overwrite")
    mode.add_argument("--seal", action="store_true", help="write a new manifest, refuse to overwrite")
    cli.add_argument("--binaries", type=Path)
    opt = cli.parse_args()
    where = DATA / "raw"
    build = offline(opt.build or where / "validation", opt.binaries)
    print("Verified 2 KiB pairs, FP32 attention, occupancy, sanitizer and RV32 vectors.")
    if opt.build:
        return
    partial = opt.preview or opt.session is not None
    tables = board(opt.session or where, build)
    if partial:
        for name in ("story.csv", "comparisons.csv"):
            if name in tables:
                print(tables[name], end="")
        return
    for name, data in tables.items():
        path = DATA / name
        if opt.emit and not path.exists():
            with path.open("x") as f:
                f.write(data)
        check(path.read_bytes() == data.encode(), "unexpected table " + name)
    sums = DATA / "SHA256SUMS"
    # A later board group can still be running when the report first uses this table.
    if opt.emit and not (DATA / "SHA256SUMS").exists():
        print("Verified derived tables. Sealing is a separate step.")
        return
    paths = {r.DATA / "SHA256SUMS", r.RECORD / "SHA256SUMS", handoff.DATA / "SHA256SUMS",
             ROOT / "results/20261230-lanes/SHA256SUMS"}
    for base in (DATA, HERE):
        paths.update(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts and
                     p.name not in ("SHA256SUMS", ".DS_Store"))
    body = "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    if opt.seal:
        with sums.open("x") as f:
            f.write(body)
    if not opt.emit or sums.exists():
        check(sums.read_text() == body, "changed row evidence")
    print("A7 row layout, story, counters and SD copies verified.")


if __name__ == "__main__":
    main()
