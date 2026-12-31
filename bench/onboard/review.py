#!/usr/bin/env python3
"""Rebuild the A7 story comparisons from immutable board logs. No hardware needed."""
from argparse import ArgumentParser
from decimal import Decimal as D
from pathlib import Path
import re
import sys

from readback import check_archive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "onepass"))
import pair
from bounds import as_csv
from replay import MODEL, STORY, account, args, check, control, digest, fields, onepass
from stage import DATA, hashes

RECORD = ROOT / "results/20261230-onepass"
ORDERS = {"pair": ("new", "b6"), "control": ("scalar",), "reverse": ("b6", "new")}
KEY = {"b6": "A", "new": "B", "scalar": "C"}
TOTAL = {"b6": 1438346880, "new": 490182336, "scalar": 490182336}
REFERENCE = control(pair.OLD.read_text())


def single(raw, tag):
    rows = fields(raw, tag)
    check(len(rows) == 1, "missing or duplicate " + tag)
    return rows[0]


def inputs(folder, binaries=None):
    """Anchor A and B in the previous releases. Check the C build and execution."""
    ab = pair.preview()
    cfg = folder / "host/environment.txt"
    env = cfg.read_text()
    check("riscv32" in env and "sector_bytes=512" in env and
          hashes(cfg)["qwen2.5.reference.a7q4c.sums"] == MODEL[1], "board and checksum table")
    clock = (folder / "host/clock.txt").read_text().splitlines()[0].split()
    check(clock[0].split("=")[1] == clock[1].split("=")[1], "initial clock")
    ids = folder / "host/programs.txt"
    check(hashes(ids) == ab, "program identities")
    plans = [{k: str(v) for k, v in account(n, g)[0].items()} for n, g in [(64, 2), (512, 17)]]
    check(fields(ids.read_text(), "onepass") == plans, "dry plans")
    check([r.split()[1] for r in REFERENCE[0]] == ["13", "1634"] and
          REFERENCE[1] == ["9859132d50749fb2", "9ad1cd68d7455072"], "RV32 reference")

    log = folder / "control/build.txt"
    build = hashes(log)
    sources = ("compact.c stream.c compact.h kernel.h model.h profile.h stream.h weights-check.h "
               "onepass/main.c onepass/plan.c onepass/dot4.h onepass/plan.h onepass/dot4.S onepass/Makefile")
    check(all(build[p] == digest(ROOT / p) for p in sources.split()), "control sources")
    check(tuple(build["/in/model.a7q4c" + x] for x in ("", ".sums")) == MODEL and
          build["/in/prompt.txt"] == digest(STORY), "control inputs")
    commands = [s for s in log.read_text().splitlines() if "-o \"/out/bin/" in s]
    check(len(commands) == 2 and "-DONEPASS_SCALAR" in commands[1] and
          commands[0] == commands[1].replace("-DONEPASS_SCALAR ", "").replace("/scalar", "/a7-qwen-onepass"),
          "control compiler flags")
    check(build["/out/bin/a7-qwen-onepass"] == ab["new"], "reproduction of B")
    c = {"scalar": build["/out/bin/scalar"], "prompt.txt": digest(STORY),
         "scalar.sh": digest(HERE / "scalar.sh")}
    check(all(f"{c[k]}  {k}" in (HERE / "scalar.sh").read_text() for k in ("scalar", "prompt.txt")),
          "pinned control")
    qemu = (folder / "control/story.txt").read_text()
    onepass(qemu, 64, 2)
    check(qemu.splitlines()[0] == "args " + " ".join(args("story", "scalar")) and
          qemu.endswith("exit rc=0\n") and single(qemu, "done")["generated"] == "2" and
          control(qemu) == REFERENCE, "control emulation")
    if binaries:
        for key, name in [("b6", "b6"), ("new", "rv32/a7-qwen-onepass"), ("scalar", "rv32/scalar")]:
            check(digest(binaries / name) == (ab | c)[key], f"binary {key}")
    return ab, c


def read_group(folder, label, identities):
    """Link host copy, SD readback and driver digest, including order and exit."""
    order = ORDERS[label]
    archive, names = check_archive(label, folder)
    console = folder / (label + ".console")
    receipt = folder / (label + ".sd")
    out = console.read_text()
    if label != "control":
        pair.verify(folder, label)
        end = f"pair complete {label} " + "".join(KEY[p].lower() for p in order)
    else:
        end = "control complete control"
    check(out.splitlines()[-1] == end, label + " not complete")
    start = re.findall(r"^start (\w+) (\d+)$", out, re.M)
    check([s[0] for s in start] == list(order), "run order " + label)
    expected = identities | {f: digest(folder / f) for f in names}
    check(hashes(console) == hashes(receipt) == expected and
          receipt.read_text().splitlines()[0] == "archive=" + archive, label + " copies disagree")
    for path in (console, receipt):
        check(sum(bool(re.match(r"^[0-9a-f]{64}  ", s)) for s in path.read_text().splitlines())
              == len(expected), "duplicate hash " + path.name)
    for (program, epoch), name in zip(start, names, strict=True):
        raw = (folder / name).read_text()
        case = single(raw, "case")
        check(case["program"] == program and int(epoch) <= int(case["epoch"]) <= int(epoch) + 2,
              name + " start")
        check(raw.splitlines()[1] == "args " + pair.ARGS["b6" if program == "b6" else "new"] and
              re.search(r"\nexit rc=0 epoch=\d+\n\Z", raw), name + " launch and exit")
        check(control(raw) == REFERENCE and single(raw, "done")["generated"] == "2", name + " outputs")
        check(case["swappiness"] == "60" and case["readahead_kib"] == "128", name + " system settings")
        if program != "b6":
            onepass(raw, 64, 2)
        yield program, raw


def delta(before, after, key):
    result = int(after[key]) - int(before[key])
    check(result >= 0, "device counter reset " + key)
    return result


def layers(raw):
    rows = {}
    for line in raw.splitlines():
        if not line.startswith("layers_s "):
            continue
        tag, pos, *values = line.split()
        check(pos.startswith("pos=") and len(values) == 24, "layer coverage")
        key = int(pos[4:])
        check(key not in rows and all(D(v) > 0 for v in values), "invalid layer times")
        rows[key] = list(map(D, values))
    return rows


def profile(raw, run, program):
    """Keep timing and system accounting separate. Init belongs to TTFT only."""
    case, end = single(raw, "case"), single(raw, "exit")
    done, ready = single(raw, "done"), single(raw, "ready")
    mode = "synchronous" if program == "b0" else "double-buffer"
    check(ready["prefetch"] == mode and ready["tile_kib"] == "512", "stream layout")
    estimate = int((single(raw, "plan") if program in ("b0", "b6") else ready)["estimate"])
    check(0 < estimate <= 80 << 20, "explicit budget")
    prefill = fields(raw, "prefill")
    decode = single(raw, "decode")
    steps = prefill + [decode]
    pos = list(range(0, 64, {"b0": 4, "b6": 8}.get(program, 64))) + [64]
    check([int(x["pos"]) for x in steps] == pos and
          [int(x["input"]) for x in steps] == [64 // (len(pos) - 1)] * (len(pos) - 1) + [1],
          "unexpected batches")
    traffic, snaps, table = fields(raw, "traffic"), fields(raw, "snapshot"), layers(raw)
    check([int(x["pos"]) for x in traffic] == list(table) == pos, "missing counters or layer timings")
    expected = [("start", 0), ("ready", 0)] + [("prefill", p) for p in pos[:-1]] + [("decode", 64)]
    check([(s["phase"], int(s["pos"])) for s in snaps] == expected, "incorrect snapshot order")
    check([t.get("logits") for t in traffic] == [None] * (len(pos) - 2) + REFERENCE[1],
          "wrong output positions")
    detail = []
    for i, (step, t, p) in enumerate(zip(steps, traffic, pos, strict=True)):
        prev, snap = snaps[i+1:i+3]
        elapsed, body, head = D(step["elapsed"]), sum(table[p]), D(t.get("vocab_s", "0"))
        # Intermediate batches clock stream_finish after layer 24 without a head.
        residue = elapsed - body - head
        check(residue >= D("-.002") and ("vocab_s" not in t or abs(residue) <= D(".002")),
              "elapsed time not explained by layer and head timers")
        check(0 <= int(step["fallback_rows"]) <= int(step["retries"]), "invalid recovery count")
        check(int(t["kv_used"]) == (p + int(step["input"])) * 24576, "FP32 KV occupancy")
        if program == "b0":
            check(t["read_bytes"] == t["hit_bytes"] == t["cached"] == "0", "mmap accounting")
        matrix = int(t["mapped_bytes"] if program == "b0" else t["read_bytes"])
        detail.append(dict(run=run, phase=snap["phase"], pos=p, inputs=step["input"],
                           elapsed_s=elapsed, body_s=body, vocab_s=head, tail_s=residue,
                           read_s=D(step["read_s"]), wait_s=D(step["wait_s"]),
                           check_s=D(t["check_s"]), matvec_s=D(step["matvec_s"]),
                           matrix_bytes=matrix, hit_bytes=int(t["hit_bytes"]),
                           mmc_sectors=delta(prev, snap, "mmc_sectors"), cached_bytes=int(t["cached"]),
                           kv_bytes=int(t["kv_used"]), rss_kib=snap["VmRSS"], retries=int(step["retries"]),
                           fallback_rows=int(step["fallback_rows"]), advice_errors=int(t["advice_errors"])))
    total, first = D(done["total_s"]), D(done["first_token_s"])
    start, stop = int(case["epoch"]), int(end["epoch"])
    def add(k, rows=detail):
        return sum(s[k] for s in rows)
    init = delta(snaps[0], snaps[1], "mmc_sectors")
    sectors = delta(snaps[0], snaps[-1], "mmc_sectors")
    check(init + add("mmc_sectors") == sectors, "read accounting")
    pp = detail[:-1]
    check(0 < first < total and first >= add("elapsed_s", pp) - D(".005") and
          total - first >= D(decode["elapsed"]) - D(".002") and stop - start + 1 >= total, "clock sequence")
    stats = dict(run=run, program=program, start_epoch=start, end_epoch=stop,
                 first_s=first, total_s=total, decode_s=D(decode["elapsed"]),
                 prefill_s=add("elapsed_s", pp), body_s=add("body_s", pp), vocab_s=add("vocab_s", pp),
                 init_and_profile_s=first-add("elapsed_s", pp), read_s=add("read_s", pp),
                 wait_s=add("wait_s", pp), check_s=add("check_s", pp), matvec_s=add("matvec_s", pp),
                 estimate_bytes=estimate, peak_rss_mib=D(done["peak_rss_mib"]),
                 matrix_bytes=add("matrix_bytes"), prefill_bytes=add("matrix_bytes", pp),
                 decode_bytes=detail[-1]["matrix_bytes"], mmc_sectors=sectors, init_sectors=init,
                 first_sectors=sectors-detail[-1]["mmc_sectors"], mmc_mib=D(sectors) / 2048,
                 retries=add("retries"), fallback_rows=add("fallback_rows"), advice_errors=add("advice_errors"),
                 suspect_rows=len(fields(raw, "retry_row")), **{k: delta(snaps[0], snaps[-1], k)
                 for k in ("pswpin", "pswpout", "oom_kill", "mmc_written")})
    check(stats["fallback_rows"] <= stats["suspect_rows"] <= stats["retries"], "row retry coverage")
    by_layer = [dict(run=run, layer=i+1, prefill_s=sum(table[p][i] for p in pos[:-1]),
                     decode_s=table[64][i]) for i in range(24)]
    check(add("prefill_s", by_layer) == stats["body_s"], "layer rollup")
    return stats, detail, by_layer


def effects(runs):
    """A paired difference is per request. Reuse of C is descriptive only."""
    out = []
    for group in ("pair", "reverse"):
        if group + "-B" not in runs:
            continue
        for lhs, rhs in (("A", "B"), ("A", "C"), ("C", "B")):
            base = "control-C" if lhs == "C" else group + "-" + lhs
            changed = "control-C" if rhs == "C" else group + "-" + rhs
            if base not in runs or changed not in runs:
                continue
            for k in ("first_s", "total_s", "decode_s", "body_s", "vocab_s",
                      "matrix_bytes", "mmc_mib", "peak_rss_mib"):
                x, y = D(runs[base][k]), D(runs[changed][k])
                check(x > 0 and y > 0, "invalid measured value")
                out.append(dict(kind="matched" if "C" not in (lhs, rhs) else "descriptive",
                                baseline=base, variant=changed, metric=k, before=x, after=y, saved=x-y,
                                reduction_pct=f"{100*(x-y)/x:.5f}", ratio=f"{x/y:.6f}"))
    return out


def summarize(folder, preview=False, binaries=None, pins=None):
    ab, c = inputs(pins or folder, binaries)
    runs, detail, rollup = {}, [], []
    last_exit = 0
    for label in ORDERS:
        if preview and not (folder / (label + ".sd")).exists():
            break
        for program, raw in read_group(folder, label, c if label == "control" else ab):
            run = label + "-" + KEY[program]
            stats, phases, times = profile(raw, run, program)
            check(stats["matrix_bytes"] == TOTAL[program], run + " logical matrix reads")
            check(stats["start_epoch"] >= last_exit, "runs overlap or are out of order")
            last_exit = stats["end_epoch"]
            runs[run] = stats
            detail.extend(phases)
            rollup.extend(times)
    if not runs:
        return {}
    return {"runs.csv": as_csv(list(runs.values())), "phases.csv": as_csv(detail),
            "layers.csv": as_csv(rollup), "effects.csv": as_csv(effects(runs))}


def manifest():
    paths = {DATA / "SHA256SUMS", ROOT / "bench/memory/uart.py", STORY, pair.OLD, pair.SCRIPT}
    for folder in (HERE, RECORD):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.name not in ("SHA256SUMS", ".DS_Store"))
    return "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))


def main():
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--preview", action="store_true", help="allow a completed prefix, do not write")
    modes.add_argument("--session", type=Path, help="check a new complete session against the pinned build")
    modes.add_argument("--emit", action="store_true", help="create missing tables once, refuse changes")
    modes.add_argument("--seal", action="store_true", help="first creation of the manifest, no overwrite")
    cli.add_argument("--binaries", type=Path, help="also compare b6, rv32/a7-qwen-onepass and rv32/scalar")
    opt = cli.parse_args()
    if opt.session:
        tables = summarize(opt.session, binaries=opt.binaries, pins=RECORD / "raw")
        print(tables["runs.csv"], end="")
        print(tables["effects.csv"], end="")
        return
    tables = summarize(RECORD / "raw", opt.preview, opt.binaries)
    if opt.preview:
        print(tables.get("runs.csv", "Build, board plans and emulated control checked. No complete group."), end="\n")
        return
    for name, data in tables.items():
        path = RECORD / name
        if opt.emit and not path.exists():
            with path.open("x") as f:
                f.write(data)
        check(path.read_bytes() == data.encode(), "stale table " + name)
    sums = RECORD / "SHA256SUMS"
    if opt.seal:
        with sums.open("x") as f:
            f.write(manifest())
    if not opt.emit or sums.exists():
        check(sums.read_text() == manifest(), "changed evidence or script")
    print("Verified B/A, C and A/B, both output steps per run, all phase counters and 120 layer totals.")


if __name__ == "__main__":
    main()
