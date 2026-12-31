#!/usr/bin/env python3
"""Check the two-width kernel probe independently of the measured story pairs."""
from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
import csv
import io
import re
import sys

import assemble
import geometry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "onboard"))
import review as r
from replay import MODEL, STORY, args, check, control, digest, fields, onepass
from stage import hashes
from bounds import as_csv

DATA = geometry.DATA


def probes(text):
    check(r.single(text, "shape") == {"tokens": "64", "rows": "96", "seed": "8317"} and
          "verified scalar comparison, row tails, zero scale and whole-row fallback\n" in text,
          "incomplete buffer comparison")
    wanted = [(str(w), str(i//3+1), name) for w in (896, 4864)
              for i, name in enumerate(("whole", "rows", "window", "window", "rows", "whole"))]
    rows = fields(text, "probe")
    check([(s["width"], s["pass"], s["method"]) for s in rows] == wanted, "kernel order")
    sums = {"896": "d159b795", "4864": "e0b1c347"}
    check(all(s["sum"] == sums[s["width"]] and D(s["elapsed"]) > 0 for s in rows), "output buffer or time")
    return rows


def check_build(folder, binaries=None):
    check((DATA / "geometry.csv").read_text() == geometry.report(), "cache geometry")
    b = hashes(folder / "build.txt")
    check(b["onepass/main.c"] == sha256(assemble.render().encode()).hexdigest(), "staged main")
    for p in ("compact.c compact.h model.h kernel.h stream.c stream.h weights-check.h profile.h "
              "onepass/Makefile onepass/dot4.h onepass/dot4.S onepass/plan.c onepass/plan.h").split():
        check(b[p] == digest(ROOT / p), "source " + p)
    check(b["onepass/original.c"] == assemble.PIN, "original source")
    check((b["/in/model.a7q4c"], b["/in/model.a7q4c.sums"]) == MODEL and
          b["/in/prompt.txt"] == digest(STORY), "model and prompt")
    for name in ("probe.c", "window.h"):
        check(digest(HERE / name) == b["onepass/" + name], "staged " + name)
    for executable, program, script in (("probe", "dots", "probe.sh"), ("a7-qwen-onepass", "window", "window.sh")):
        pinned = b["/out/bin/" + executable]
        check(f"{pinned}  {program}" in (HERE / script).read_text(), script + " digest")
        if binaries:
            check(digest(binaries / executable) == pinned, executable)
    for host in ("sanitize", "qemu"):
        probes((folder / (host + "-probe.txt")).read_text())
    rv = (folder / "qemu-story.txt").read_text()
    onepass(rv, 64, 2)
    check(rv.endswith("exit rc=0\n") and rv.splitlines()[0] == "args " + " ".join(args("story", "new"))
          and control(rv) == r.REFERENCE, "RV32 story")
    for name, n in (("tail", 5), ("story", 64)):
        results = []
        for program in ("original", "window"):
            log = (folder / f"sanitize-{name}-{program}.txt").read_text()
            expected = " ".join(["--profile", "--new", "2", "model.a7q4c", *STORY.read_text().split()[:n]])
            check(log.splitlines()[0] == "args " + expected and log.endswith("exit rc=0\n") and
                  not re.search(r"runtime error:|Sanitizer|SUMMARY:", log), name + " sanitizers")
            onepass(log, n, 2)
            results.append(control(log))
        check(results[0] == results[1] and list(map(len, results[0])) == [2, 2], "sanitized " + name)
    return b


def onboard(folder, label, expected):
    archive, names = r.check_archive(label, folder)
    console, receipt = folder / (label + ".console"), folder / (label + ".sd")
    text = (folder / names[0]).read_text()
    end = "probe complete probe" if label == "probe" else "window complete cache"
    check(console.read_text().splitlines()[-1] == end and receipt.read_text().splitlines()[0] == "archive=" + archive,
          "driver or SD archive")
    check(hashes(console) == hashes(receipt) == expected | {names[0]: digest(folder / names[0])},
          "log or binary hash")
    check(re.search(r"\nexit rc=0 epoch=\d+\n\Z", text), label + " exit")
    return text


def ratios(rows):
    times = {(int(s["pass"]), s["method"], int(s["width"])): D(s["elapsed"]) for s in rows}
    table = []
    for turn in (1, 2):
        for method in ("whole", "rows", "window"):
            short, long = (times[turn, method, w] for w in (896, 4864))
            score = 11776*short + 896*long
            if method == "whole":
                base = score
            table.append(dict(round=turn, method=method, short_s=short, long_s=long, score=score,
                              reduction_pct=f"{100*(base-score)/base:.4f}", below_whole=int(score < base)))
    return table


def forecasts(measurements):
    """Replay the recorded 96-row to 24-layer extrapolation using the two original B logs."""
    before = r.summarize(r.RECORD / "raw")["runs.csv"]
    runs = {s["run"]: s for s in csv.DictReader(io.StringIO(before))}
    scores = {(row["round"], row["method"]): row["score"] for row in measurements}
    pinned = [s.split("|")[2:-1] for s in (DATA / "PREDICTION.md").read_text().splitlines()
              if s.startswith(("| 正序 |", "| 反序 |"))]
    check(len(pinned) == 2, "missing L1 predictions")
    out = []
    for i, name in enumerate(("pair-B", "reverse-B"), 1):
        whole, window = (scores[i, k] * 24 / 96 for k in ("whole", "window"))
        prior = D(runs[name]["body_s"])
        saved = whole - window
        predicted = prior - saved
        stored = [D(x.strip().replace(",", "")) for x in pinned[i-1]]
        check(stored == [whole, window, saved, prior, predicted], "L1 forecast disagrees with probe or B")
        out.append(dict(round=i, baseline=name, baseline_body_s=prior, predicted_saving_s=saved,
                        predicted_body_s=predicted))
    return out


def compare(measurements, run):
    check(run["run"] == "cache-D" and run["body_s"] > 0, "expected one D request")
    rows = []
    for row in forecasts(measurements):
        saved = row["baseline_body_s"] - run["body_s"]
        rows.append(dict(**row, variant=run["run"], observed_body_s=run["body_s"],
                         observed_saving_s=saved, observed_minus_predicted_s=saved-row["predicted_saving_s"],
                         reduction_pct=f'{100*saved/row["baseline_body_s"]:.5f}'))
    return rows


def check_board(raw, build, only_probe):
    text = onboard(raw, "probe", {"probe.sh": digest(HERE / "probe.sh"), "dots": build["/out/bin/probe"]})
    check(r.single(text, "case")["program"] == "dots", "probe program")
    measurements = ratios(probes(text))
    proceed = all(s["below_whole"] for s in measurements if s["method"] == "window")
    out = {"probe.csv": as_csv(measurements)}
    print(out["probe.csv"], end="")
    print("Test the full request." if proceed else "Stop after the probe.")
    if only_probe:
        return out
    if not proceed:
        check(not list(raw.glob("cache*")), "a follow-up would conflict with the protocol")
        return out
    req = onboard(raw, "cache", {"window.sh": digest(HERE / "window.sh"), "prompt.txt": digest(STORY),
                                 "window": build["/out/bin/a7-qwen-onepass"]})
    case = r.single(req, "case")
    check(case["program"] == "window" and case["swappiness"] == "60" and case["readahead_kib"] == "128" and
          req.splitlines()[1] == "args " + r.pair.ARGS["new"] and r.single(req, "done")["generated"] == "2"
          and control(req) == r.REFERENCE, "story setup or reference")
    onepass(req, 64, 2)
    run, phases, layers = r.profile(req, "cache-D", "window")
    check(run["matrix_bytes"] == r.TOTAL["new"], "traffic changed")
    out.update({"request.csv": as_csv([run]), "layers.csv": as_csv(layers), "phases.csv": as_csv(phases),
                "prediction-error.csv": as_csv(compare(measurements, run))})
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", type=Path, help="check only the offline build record in this folder")
    mode.add_argument("--probe", action="store_true", help="read the decision without expecting more logs")
    mode.add_argument("--session", type=Path, help="verify a new A7 capture, print the decision and any request")
    mode.add_argument("--emit", action="store_true", help="create missing tables, refuse to overwrite")
    mode.add_argument("--seal", action="store_true", help="create a new manifest, refuse to overwrite")
    parser.add_argument("--binaries", type=Path)
    opt = parser.parse_args()
    raw = DATA / "raw"
    build = check_build(opt.build or raw / "validation", opt.binaries)
    print("Verified cache geometry, input identities, sanitizer and RV32 comparisons.")
    if opt.build:
        return
    if opt.session:
        tables = check_board(opt.session, build, not (opt.session / "cache.sd").exists())
        if "request.csv" in tables:
            print(tables["request.csv"], end="")
        return
    tables = check_board(raw, build, opt.probe)
    if opt.probe:
        return
    for name, data in tables.items():
        path = DATA / name
        if opt.emit and not path.exists():
            with path.open("x") as f:
                f.write(data)
        check(path.read_bytes() == data.encode(), "stale " + name)
    sums = DATA / "SHA256SUMS"
    # A later board group can still be running when the report first uses this table.
    if opt.emit and not (DATA / "SHA256SUMS").exists():
        print("Verified derived tables. Sealing is a separate step.")
        return
    paths = {r.RECORD / "SHA256SUMS", r.DATA / "SHA256SUMS"}
    for folder in (DATA, HERE):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.name not in ("SHA256SUMS", ".DS_Store"))
    data = "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    if opt.seal:
        with sums.open("x") as f:
            f.write(data)
    if not opt.emit or sums.exists():
        check(sums.read_text() == data, "cache experiment manifest")


if __name__ == "__main__":
    main()
