#!/usr/bin/env python3
"""Recompute page controls and story differences using hardware receipts and RV32 references."""
from argparse import ArgumentParser
from decimal import Decimal as D
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import io
import re
import sys

import access
import materialize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/20261230-lanes"
sys.path.insert(0, str(HERE.parent / "onboard"))
import review as r
from replay import MODEL, STORY, check, control, digest, fields, onepass
from stage import hashes
from bounds import as_csv

spec = spec_from_file_location("handoff", HERE.parent / "handoff/verify.py")
handoff = module_from_spec(spec)
spec.loader.exec_module(handoff)
CUT = handoff.DATA / "raw/rv32"


def page_loop(raw):
    check(r.single(raw, "shape") == {"page_bytes": "4096", "groups": str(access.TIMES),
          "loads_per_group": "160"} and "same arithmetic, page offsets and output sums\n" in raw, "loop coverage")
    reference = [sum((1+(13*j+6)%15) * ((17*j+38*t)%255) + (1+(11*j+5)%15) * ((5*j+21*t)%255)
                     for j in range(32)) for t in range(4)]
    rows = fields(raw, "pages")
    order = [(1,3), (1,4), (1,5), (2,5), (2,4), (2,3)]
    check([(int(row["pass"]), int(row["count"])) for row in rows] == order, "page order")
    check(all(list(map(int, row["sums"].split(","))) == reference and D(row["elapsed"]) > 0 for row in rows),
          "inner-loop result")
    return {(turn,pages): D(s["elapsed"]) for (turn,pages),s in zip(order,rows,strict=True)}


def offline(folder, binaries=None):
    b = hashes(folder / "build.txt")
    with TemporaryDirectory() as d:
        stage = Path(d) / "src"
        materialize.stage(stage)
        for name in [*materialize.BASE, "pages.c", "repeat.S"]:
            check(digest(stage / name) == b[name], "staged source " + name)
    check((b["/in/model.a7q4c"], b["/in/model.a7q4c.sums"]) == MODEL and
          b["/in/prompt.txt"] == digest(STORY) and b["/in/cut.ids"] == digest(CUT / "cut.ids"), "RV32 inputs")
    for name in ("pages", "check", "a7-qwen-onepass"):
        sha = b["/out/bin/" + name]
        if name != "check":
            check(sha + "  " + ("pages" if name == "pages" else "lanes") in
                  (HERE / "lanes.sh").read_text(), "pinned " + name)
        if binaries:
            check(digest(binaries / name) == sha, name)
    expected = ("1024 bitwise dot comparisons passed, including zero and fallback scales\n"
                "524800 layouts, 3072 complete matrix walks, max unused 11968 bytes\n")
    for label in ("qemu", "sanitize"):
        check((folder / (label+"-check.txt")).read_text() == expected, label + " check")
    page_loop((folder / "qemu-pages.txt").read_text())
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
        onepass(log, n, g)
        check(control(log) == reference and list(map(len,reference)) == [g,g], "control " + name)
    return b, access.address_sets(folder / "repeat.asm")


def board_file(folder, label, b):
    name, files = r.check_archive(label, folder)
    console = folder / (label + ".console")
    receipt = folder / (label + ".sd")
    program = "pages" if label == "pages" else "lanes"
    key = "/out/bin/pages" if label == "pages" else "/out/bin/a7-qwen-onepass"
    ids = {program: b[key], "lanes.sh": digest(HERE / "lanes.sh"), files[0]: digest(folder / files[0])}
    if label != "pages":
        if label == "longer":
            ids["cut.ids"] = digest(CUT / "cut.ids")
        else:
            ids["prompt.txt"] = digest(STORY)
    check(hashes(console) == hashes(receipt) == ids and receipt.read_text().splitlines()[0] == "archive=" + name
          and console.read_text().splitlines()[-1] == "lanes complete " + label, "SD or inputs " + label)
    text = (folder / files[0]).read_text()
    case = r.single(text, "case")
    check(case["program"] == program and case["swappiness"] == "60" and case["readahead_kib"] == "128" and
          re.search(r"\nexit rc=0 epoch=\d+\n\Z", text), "settings or exit " + label)
    return text


def predict(p):
    result = []
    for turn in (1,2):
        a,b,c = (p[turn,i] for i in (3,4,5))
        difference = c-b
        result.append(dict(round=turn, three_s=a, four_s=b, five_s=c, ratio_5_4=f"{c/b:.5f}",
                           change_4_3_s=b-a, change_5_4_s=difference,
                           nominal_cycles_per_load=f"{difference*75000000/(access.TIMES*160):.4f}",
                           scale=access.GROUPS//access.TIMES,
                           predicted_difference_s=difference * access.GROUPS / access.TIMES))
    return result


def extrapolate(estimates):
    """Ignore the single scalar tail when predicting a 241-token change."""
    groups = access.GROUPS * (241//4) // (64//4)
    check(groups == 335462400, "long four-lane request")
    return [dict(round=row["round"], groups=groups, scalar_tail=241%4,
                 predicted_difference_s=row["change_5_4_s"] * groups / access.TIMES)
            for row in estimates]


def deviations(before, after, estimate, scenario):
    predicted = D(estimate["predicted_difference_s"])
    result = []
    for metric in ("first_s", "body_s"):
        base, observed = D(before[metric]), D(after[metric])
        saved = base-observed
        result.append(dict(request=scenario, source_round=estimate["round"], metric=metric,
                           B_s=base, E_s=observed, predicted_saving_s=predicted, observed_saving_s=saved,
                           observed_minus_predicted_s=saved-predicted,
                           relative_to_prediction_pct=f"{100*(saved-predicted)/predicted:.5f}" if predicted else "",
                           predicted_E_s=base-predicted))
    return result


def story(folder, label, b):
    raw = board_file(folder, label, b)
    check(raw.splitlines()[1] == "args " + r.pair.ARGS["new"] and control(raw) == r.REFERENCE and
          r.single(raw, "done")["generated"] == "2", "story inputs or scores")
    onepass(raw, 64, 2)
    run, phases, layers = r.profile(raw, label+"-E", "lanes")
    check(run["matrix_bytes"] == r.TOTAL["new"], "logical bytes")
    return run, phases, layers


def compare(records):
    effects = []
    for name, run in records.items():
        if run["program"] != "lanes":
            continue
        side = "pair" if name == "early-E" else "reverse"
        for base in (side+"-A", side+"-B", "control-C"):
            if base not in records:
                continue
            old = records[base]
            for key in ("first_s", "total_s", "body_s", "decode_s", "mmc_mib", "matrix_bytes", "peak_rss_mib"):
                x,y = D(old[key]),D(run[key])
                effects.append(dict(baseline=base, variant=name, metric=key, before=x, after=y, saved=x-y,
                                    reduction_pct=f"{100*(x-y)/x:.5f}", ratio=f"{x/y:.6f}"))
    return effects


def board(folder, standard, b, trace, partial=False):
    raw = board_file(folder, "pages", b)
    estimates = predict(page_loop(raw))
    out = {"loop.csv": as_csv(trace), "prediction.csv": as_csv(estimates)}
    out["extrapolation.csv"] = as_csv(extrapolate(estimates))
    if partial and not (folder / "early.sd").exists():
        return out
    main = r.summarize(standard, preview=partial, pins=r.RECORD / "raw")
    records = {x["run"]: x for x in csv.DictReader(io.StringIO(main["runs.csv"]))}
    phases, layers = [], []
    for label in ("early", "late"):
        if partial and not (folder / (label+".sd")).exists():
            break
        run, steps, row_times = story(folder, label, b)
        records[run["run"]] = run
        phases.extend(steps)
        layers.extend(row_times)
    order = ("pair-B", "pair-A", "early-E", "control-C", "late-E", "reverse-A", "reverse-B")
    actual = sorted(records, key=lambda name: int(records[name]["start_epoch"]))
    check(tuple(actual) == order[:len(actual)], "A7 request order")
    stop = 0
    for name in actual:
        x = records[name]
        check(int(x["start_epoch"]) >= stop, "overlap " + name)
        stop = int(x["end_epoch"])
    check(int(records["pair-A"]["end_epoch"]) <= int(r.single(raw,"case")["epoch"]) and
          int(r.single(raw, "exit")["epoch"]) <= int(records["early-E"]["start_epoch"]), "probe interval")
    effects = compare(records)
    out.update({"story.csv": as_csv([records[k] for k in actual]), "comparisons.csv": as_csv(effects),
                "phases.csv": as_csv(phases), "layers.csv": as_csv(layers)})
    errors = []
    for i, (old, new) in enumerate((("pair-B", "early-E"), ("reverse-B", "late-E"))):
        if old in records and new in records:
            errors.extend(deviations(records[old], records[new], estimates[i], old+"_"+new))
    if errors:
        out["prediction-error.csv"] = as_csv(errors)
    if (folder / "longer.sd").exists():
        request = board_file(folder, "longer", b)
        reference = handoff.verify_reference(CUT)
        longer = handoff.verify_timeline(request, reference, "lanes")
        check(int(r.single(request, "case")["epoch"]) >= stop, "longer run order")
        out.update({"long-" + name: text for name, text in longer.items()})
        cut = handoff.DATA / "raw" if folder == DATA/"raw" else folder
        if (cut / "cut.sd").exists():
            earlier = handoff.verify_board(cut, reference)
            end = int(r.single((cut / "cut-new.txt").read_text(), "exit")["epoch"])
            check(stop < end <= int(r.single(request, "case")["epoch"]), "handoff order")
            def times(tables):
                def first(f):
                    return next(csv.DictReader(io.StringIO(tables[f+".csv"])))
                return {"first_s":first("request")["first_s"], "body_s":first("phases")["body_s"]}
            old, new = times(earlier), times(longer)
            out["long-error.csv"] = as_csv([row for projection in extrapolate(estimates)
                                      for row in deviations(old, new, projection, "cut-B_longer-E")])
    return out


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
    build, trace = offline(opt.build or where / "validation", opt.binaries)
    print("Verified the production group loads, scalar fallback, sanitizer and both RV32 requests.")
    if opt.build:
        return
    partial = opt.preview or opt.session is not None
    tables = board(opt.session or where, opt.session or r.RECORD / "raw", build, trace, partial)
    if partial:
        for name in ("prediction.csv","story.csv","prediction-error.csv","long-request.csv","long-error.csv"):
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
             ROOT / "results/20261230-l1/SHA256SUMS"}
    for base in (DATA, HERE):
        paths.update(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts and
                     p.name not in ("SHA256SUMS", ".DS_Store"))
    body = "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    if opt.seal:
        with sums.open("x") as f:
            f.write(body)
    if not opt.emit or sums.exists():
        check(sums.read_text() == body, "changed lanes evidence")
    print("Hardware loop, timing evidence, memory counters, outputs and SD backups verified.")


if __name__ == "__main__":
    main()
