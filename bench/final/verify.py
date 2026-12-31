#!/usr/bin/env python3
"""Check B0 and the selected complete path on one 64-input, two-output story."""
from argparse import ArgumentParser
from decimal import Decimal as D
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/20261230-final"
spec = spec_from_file_location("twin_review", HERE.parent / "twin/verify.py")
t = module_from_spec(spec)
spec.loader.exec_module(t)
r = t.r
from bounds import as_csv
from replay import MODEL, STORY, check, control, digest, fields
from stage import hashes

FALLBACK = "63507a8d08b0963a156fee8fb5c3729563ae01c1e0d5921ad0b2ceada7557984"
FLAGS = ("--policy B0 --profile --cold --ctx 1024 --new 2 --batch 4 --fill eager "
         "--cache-mib 64 --tile-kib 512 --budget-mib 80 --fallback")
BODY = 24 * 8386560
HEAD = 76575744
REFERENCE = r.REFERENCE


def arguments(flags, model):
    return "args " + " ".join([flags, model[:-1], model, *STORY.read_text().split()])


def mapped(text, offline=False):
    """The mapped engine reports zero read_bytes even when every layer is visited."""
    model = "model.a7q4c" if offline else r.pair.MODEL
    check(text.splitlines()[0 if offline else 1] == arguments(FLAGS, model), "B0 arguments")
    check(control(text) == REFERENCE and r.single(text, "done")["generated"] == "2" and
          r.single(text, "exit")["rc"] == "0", "B0 outputs")
    ready = r.single(text, "ready")
    plan = r.single(text, "plan")
    check(all(ready[k] == v for k, v in dict(batch="4", dot="fixed", format="compact36",
          context="1024", budget_mib="80", tile_kib="512", prefetch="synchronous").items()),
          "B0 engine configuration")
    check(all(plan[k] == v for k, v in dict(policy="B0", fill="eager", cold="1", cache_tiles="0",
          cache_payload="0", pool_bytes="0", estimate="32322008", preload_bytes="0").items()),
          "unexpected mapping or cache")
    steps = fields(text, "prefill") + [r.single(text, "decode")]
    traffic = fields(text, "traffic")
    pos = list(range(0, 65, 4))
    check([int(s["input"]) for s in steps] == [4]*16 + [1] and
          [int(s["pos"]) for s in steps] == [int(s["pos"]) for s in traffic] ==
          list(r.layers(text)) == pos, "B0 phases")
    check([t.get("logits") for t in traffic] == [None]*15 + REFERENCE[1], "head placement")
    count = []
    for s, item in zip(steps, traffic, strict=True):
        start = int(s["pos"])
        end = start + int(s["input"])
        expected = BODY + HEAD * (end >= 64)
        check(int(item["mapped_bytes"]) == expected and
              all(item[k] == "0" for k in ("read_bytes", "hit_bytes", "cached", "kv_pool", "evicted")) and
              int(item["kv_used"]) == end*24576, "mapped or KV accounting")
        if offline:
            check(s["retries"] == s["fallback_rows"] == "0", "recovery in RV32 reference")
        count.append(dict(pos=start, inputs=s["input"], body_bytes=BODY, head_bytes=expected-BODY,
                          mapped_bytes=expected, kv_used=end*24576))
    return count


def exact_hashes(path, expected):
    check(hashes(path) == expected and
          sum(bool(re.match("^[0-9a-f]{64}  ", line)) for line in path.read_text().splitlines())
          == len(expected), "missing, duplicate or different file hashes in " + path.name)


def offline(folder, binaries=None):
    sha = r.pair.preview()["b6"]
    if binaries:
        check(digest(binaries / "b6") == sha, "B0 executable")
    exact_hashes(folder / "inputs.txt",
                 {"b6": sha, "prompt.txt": digest(STORY), "model.a7q4c": MODEL[0],
                  "model.a7q4c.sums": MODEL[1], "model.a7q4": FALLBACK})
    return sha, mapped((folder / "initial.txt").read_text(), True)


def captured(folder, label, sha):
    program, driver = {"initial": ("b6", "base.sh"), "single": ("word", "single.sh")}[label]
    archive, names = r.check_archive(label, folder)
    name = label + "-" + program + ".txt"
    path = folder / name
    text = path.read_text()
    console = folder / (label + ".console")
    receipt = folder / (label + ".sd")
    out = console.read_text()
    start, = re.findall(r"^start " + program + r" (\d+)$", out, re.M)
    case = r.single(text, "case")
    check(names == [name] and receipt.read_text().splitlines()[0] == "archive=" + archive and
          out.splitlines()[-1] == program + " complete " + label, "archive or driver")
    expected = {program: sha, driver: digest(HERE / driver), "prompt.txt": digest(STORY), name: digest(path)}
    exact_hashes(console, expected)
    exact_hashes(receipt, expected)
    check(case["program"] == program and case["swappiness"] == "60" and case["readahead_kib"] == "128" and
          int(start) <= int(case["epoch"]) <= int(start)+2 and re.search(r"\nexit rc=0 epoch=\d+\n\Z", text),
          "launch or exit " + label)
    return text


def measured(text, label, program, reader, dot):
    run, phases, layers = r.profile(text, label, program)
    snaps = fields(text, "snapshot")
    for key in ("pgmajfault", "workingset_refault_file", "mmc_reads"):
        run[key] = r.delta(snaps[0], snaps[-1], key)
    run.update(reader=reader, single=dot, bypasses=sum(int(x["bypasses"]) for x in fields(text, "reader")),
               sampled_max_anon_kib=max(int(s["RssAnon"]) for s in snaps),
               sampled_max_file_kib=max(int(s["RssFile"]) for s in snaps))
    expected = 17*BODY + 2*HEAD if program == "b0" else r.TOTAL["new"]
    check(run["matrix_bytes"] == expected and run["mmc_mib"] > 0, label + " matrix or device accounting")
    return run, phases, layers


def memory_steps(text, run, phases):
    """Keep point samples separate from operating system counter deltas."""
    samples = fields(text, "snapshot")
    points = [("ready", 0)] + [(p["phase"], p["pos"]) for p in phases]
    check([(s["phase"], int(s["pos"])) for s in samples] == [("start", 0)] + points,
          "memory snapshot order")
    deltas = ("mmc_reads", "mmc_sectors", "mmc_written", "pgmajfault", "workingset_refault_file",
              "pswpin", "pswpout", "oom_kill", "pgsteal_direct", "pgsteal_kswapd",
              "pgscan_direct", "pgscan_kswapd")
    rows = []
    for previous, s in zip(samples[:-1], samples[1:], strict=True):
        row = dict(run=run["run"], phase=s["phase"], pos=int(s["pos"]))
        for k in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "VmSwap", "VmPTE", "MemAvailable", "Cached"):
            row[k+"_kib"] = int(s[k])
        check(row["VmHWM_kib"] >= row["VmRSS_kib"] >= row["RssFile_kib"] + row["RssAnon_kib"],
              "RSS snapshots")
        for k in ("zram_orig", "zram_compr", "zram_used"):
            row[k+"_bytes"] = int(s[k])
        row.update({"delta_"+k: r.delta(previous, s, k) for k in deltas})
        rows.append(row)
    check([s["delta_mmc_sectors"] for s in rows] ==
          [run["init_sectors"]] + [p["mmc_sectors"] for p in phases], "phase sector rollup")
    for k in deltas:
        if k in run:
            check(sum(s["delta_"+k] for s in rows) == run[k], "memory counter rollup "+k)
    return rows


def effects(before, after):
    rows = []
    for metric in ("first_s", "total_s", "decode_s", "body_s", "matrix_bytes", "mmc_mib", "peak_rss_mib"):
        a, b = D(before[metric]), D(after[metric])
        check(a > 0 and b > 0, "nonpositive " + metric)
        unit = {"total_s": "requests_per_s", "mmc_mib": "requests_per_mmc_mib"}.get(metric, "")
        rows.append(dict(metric=metric, before=a, after=b, saved=a-b, reduction_pct=f"{100*(a-b)/a:.6f}",
                         change_pct=f"{100*(b-a)/a:.6f}", ratio=f"{a/b:.8f}", rate=unit,
                         rate_gain_pct=f"{100*(a-b)/b:.6f}" if unit else ""))
    return rows


def selected(folder, twin_folder):
    """A failed pair probe must have a separately measured one-row endpoint."""
    prior = None if twin_folder == t.DATA / "raw" else twin_folder
    check(((prior or t.g.DATA / "raw") / "sector.sd").is_file() and
          ((prior or t.w.DATA / "raw") / "word.sd").is_file(),
          "both decode decisions required")
    sha, tables = t.offline(t.DATA / "raw/validation")
    t.onboard(twin_folder, sha, tables)
    paired = tables["decision.txt"] == "twin_probe_pass=1\n"
    reader, dot = t.selected(twin_folder)
    check(not (folder / "single.sd").exists() if paired else not (twin_folder / "combined.sd").exists(),
          "endpoint disagrees with probe")
    if paired:
        text = t.captured(twin_folder, "combined", sha)
        return measured(text, "combined-I", "twin", reader, dot)
    sha = hashes(t.w.DATA / "raw/validation/build.txt")[t.g.PROGRAM]
    text = captured(folder, "single", sha)
    flags = f"--profile --new 2 --reader {reader} --dot {dot} --cold --fallback"
    check(text.splitlines()[1] == arguments(flags, r.pair.MODEL) and r.single(text, "dot") == {"single": dot},
          "one-row settings")
    t.g.validate(text, reader, REFERENCE, 64, 2)
    return measured(text, "single-H", "word", reader, dot)


def analyze(folder, preview=False, binaries=None, session=False):
    sha, rows = offline((DATA / "raw" if session else folder) / "rv32", binaries)
    tables = {"mapping.csv": as_csv(rows)}
    if preview and not (folder / "initial.sd").is_file():
        return tables
    text = captured(folder, "initial", sha)
    check(mapped(text) == rows, "RV32 and A7 visits")
    a, pa, la = measured(text, "initial-B0", "b0", "mmap", "byte")
    twin = folder if session else t.DATA / "raw"
    micro_end = int(r.single((twin / "micro-twin.txt").read_text(), "exit")["epoch"])
    check(micro_end <= a["start_epoch"], "B0 before probe completed")
    if preview and not any(p.exists() for p in (folder / "single.sd", twin / "combined.sd")):
        return tables | {"requests.csv": as_csv([a])}
    b, pb, lb = selected(folder, twin)
    check(a["end_epoch"] <= b["start_epoch"], "endpoint before B0 completed")
    src = twin / "combined-twin.txt" if b["program"] == "twin" else folder / "single-word.txt"
    tables["memory.csv"] = as_csv(memory_steps(text, a, pa) + memory_steps(src.read_text(), b, pb))
    if b["reader"]=="direct":
        counts,events=t.w.slots.replay(t.g,src.read_text(),b["run"],64,2)
        tables["slot-counts.csv"]=as_csv(counts)
        tables["slot-focus.csv"]=as_csv(t.w.slots.focus(t.g,counts,events,64,2))
        if events:
            tables["slot-events.csv"]=as_csv(events)
    return tables | {"requests.csv": as_csv([a, b]), "phases.csv": as_csv(pa + pb),
                     "layers.csv": as_csv(la + lb), "effects.csv": as_csv(effects(a, b))}


def main():
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--session", type=Path, help="verify a complete set of board logs in one folder")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--seal", action="store_true")
    p.add_argument("--binaries", type=Path)
    opt = p.parse_args()
    tables = analyze(opt.session or DATA / "raw", opt.preview, opt.binaries, opt.session is not None)
    print("Verified B0 RV32 reference, 16 prefill batches and one decode.")
    if opt.preview or opt.session:
        print(tables.get("requests.csv", "") + tables.get("effects.csv", ""), end="")
        return
    for name, text in tables.items():
        path = DATA / name
        if opt.emit and not path.exists():
            with path.open("x") as f:
                f.write(text)
        check(path.read_bytes() == text.encode(), "different summary " + name)
    manifest = DATA / "SHA256SUMS"
    if opt.emit and not manifest.exists():
        return
    paths = {t.DATA / "SHA256SUMS"}
    for base in (DATA, HERE):
        paths.update(x for x in base.rglob("*") if x.is_file() and "__pycache__" not in x.parts
                     and x.name not in ("SHA256SUMS", ".DS_Store"))
    content = "".join(f"{digest(x)}  {x.relative_to(ROOT)}\n" for x in sorted(paths))
    if opt.seal:
        with manifest.open("x") as f:
            f.write(content)
    check(manifest.read_bytes() == content.encode(), "final proof")
    print("Verified B0 and the selected engine on the same board request.")


if __name__ == "__main__":
    main()
