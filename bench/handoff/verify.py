#!/usr/bin/env python3
"""Offline checks for the 241/3 transition. Emulator time never enters a board table."""
from argparse import ArgumentParser
from decimal import Decimal as D
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "onboard"))
import review as r
from bounds import as_csv, bound, contract
from replay import MODEL, account, args, check, control, digest, fields, onepass
from stage import hashes

DATA = ROOT / "results/20261230-handoff"
N, G = 241, 3


def verify_reference(folder):
    ids = hashes(folder / "inputs.txt")
    pinned = r.pair.preview()
    words = (folder / "cut.ids").read_text().split()
    check(words == args("cut", "b6")[-N:], "wrong input ID vector")
    check(ids == {"b6": pinned["b6"], "new": pinned["new"], "model.a7q4c": MODEL[0],
                  "model.a7q4c.sums": MODEL[1], "/out/cut.ids": digest(folder / "cut.ids")}, "emulation inputs")
    for name in ("new", "cut.ids"):
        h = ids["new" if name == "new" else "/out/cut.ids"]
        check(f"{h}  {name}" in (HERE / "cut.sh").read_text(), "driver pin " + name)
    signatures = []
    for program in ("b6", "new"):
        log = (folder / (program + ".txt")).read_text()
        check(log.splitlines()[0] == "args " + " ".join(args("cut", program)) and
              log.endswith("exit rc=0\n") and r.single(log, "done")["generated"] == "3", program + " exit")
        signatures.append(control(log))
        check(len(signatures[-1][0]) == len(signatures[-1][1]) == G, "missing outputs")
        check(not re.search(r"(retries|fallback_rows)=[1-9]", log), "reference recovery")
        if program == "b6":
            plan = r.single(log, "plan")
            check(plan["policy"] == "B6" and plan["fill"] == "first" and plan["preload_bytes"] == "0",
                  "reference policy")
            original = (r.DATA / "portable/x86_64/cut-b6.txt").read_text()
            for tag, keys in (("prefill", ["pos", "input"]), ("decode", ["pos", "input"]),
                              ("traffic", ["pos", "read_bytes", "hit_bytes", "kv_used"])):
                def counters(text):
                    return [[s[k] for k in keys] for s in fields(text, tag)]
                check(counters(log) == counters(original), "B6 " + tag)
        else:
            plan = onepass(log, N, G)
            check(plan["head"] == 1040 * 504 and plan["planned"] == 711212544 and
                  plan["planned"] - bound(N, G) == 512 and contract(N, N, G) - plan["planned"] == 81408,
                  "computed handoff and reference bounds")
    check(signatures[0] == signatures[1], "RV32 top five or full-vocabulary checksum")
    return signatures[0]


def verify_board(folder, reference):
    archive, names = r.check_archive("cut", folder)
    console, receipt = folder / "cut.console", folder / "cut.sd"
    log = console.read_text().splitlines()
    check(log[-1] == "handoff complete cut" and receipt.read_text().splitlines()[0] == "archive=" + archive,
          "board backup")
    vector = DATA / "raw/rv32/cut.ids"
    expected = {"new": r.pair.preview()["new"], "cut.ids": digest(vector),
                "cut.sh": digest(HERE / "cut.sh"), names[0]: digest(folder / names[0])}
    check(hashes(console) == hashes(receipt) == expected, "board SHA-256")
    return verify_timeline((folder / names[0]).read_text(), reference, "new")


def layer_table(layers):
    """The 24 layer timers include setup in layer 1. The vocabulary pass is separate."""
    check(list(layers) == [0, N, N + 1] and all(len(v) == 24 for v in layers.values()),
          "expected all three sets of layer times")
    return [dict(layer=i, prefill_s=x, decode1_s=y, decode2_s=z)
            for i, (x, y, z) in enumerate(zip(*layers.values(), strict=True), 1)]


def verify_timeline(raw, reference, program):
    vector = DATA / "raw/rv32/cut.ids"
    case, done = r.single(raw, "case"), r.single(raw, "done")
    check(case["program"] == program and case["swappiness"] == "60" and case["readahead_kib"] == "128",
          "run settings")
    words = vector.read_text().split()
    model = r.pair.MODEL
    launch = ["--profile", "--progress", "--new", "3", "--cold", "--fallback", model[:-1], model, *words]
    check(raw.splitlines()[1] == "args " + " ".join(launch) and
          re.search(r"\nexit rc=0 epoch=\d+\n\Z", raw) and done["generated"] == "3", "board exit")
    check(control(raw) == reference, "board top five or full-vocabulary checksums")
    plan = onepass(raw, N, G)
    ready = r.single(raw, "ready")
    check(ready["tile_kib"] == "512" and ready["prefetch"] == "double-buffer", "read mode")
    steps = fields(raw, "prefill") + fields(raw, "decode")
    traffic, snap = fields(raw, "traffic"), fields(raw, "snapshot")
    layers = r.layers(raw)
    points = [("prefill", 0), ("decode", N), ("decode", N + 1)]
    check([(s["phase"], int(s["pos"])) for s in snap] == [("start", 0), ("ready", 0)] + points,
          "snapshot coverage")
    check([int(s["input"]) for s in steps] == [N, 1, 1] and
          [int(s["pos"]) for s in steps] == list(layers) == [0, N, N + 1], "step order")
    progress = fields(raw, "progress")
    check([(s["phase"], int(s["pos"]), s["layer"]) for s in progress] ==
          [(phase, p, f"{i}/24") for phase, p in points for i in range(4, 25, 4)], "progress coverage")
    rows = []
    for i, (phase, p) in enumerate(points):
        s, t = steps[i], traffic[i]
        body, head = sum(layers[p]), D(t["vocab_s"])
        check(abs(body + head - D(s["elapsed"])) <= D(".002"), "phase timers")
        # The progress clock is read after layer timing and before the next layer.
        # Allow 0.005 s for progress rounding and 24 x 0.00005 s for layer rounding.
        for event, n in zip(progress[6*i:6*i+6], range(4,25,4), strict=True):
            elapsed = D(event["elapsed"])
            lower = sum(layers[p][:n])
            upper = sum(layers[p][:n+1]) if n < 24 else D(s["elapsed"])
            check(lower-D(".0062") <= elapsed <= upper+D(".0062"),
                  "progress outside the measured layer interval")
        capacity = plan["slab"] - p * 1024
        prefix = (capacity // 504 * 504) * 24 if p else 0
        vocab = plan["head"] if p else 0
        check(int(t["hit_bytes"]) == prefix + vocab and t["logits"] == reference[1][i], "hits or logits")
        rows.append(dict(phase=phase, pos=p, input=s["input"], elapsed_s=s["elapsed"],
                         body_s=body, vocab_s=head, matrix_bytes=t["read_bytes"], hits=t["hit_bytes"],
                         planned_layer_hits=prefix, planned_vocab_hits=vocab,
                         kv_used=t["kv_used"], slack=t["slack"],
                         mmc_sectors=r.delta(snap[i+1], snap[i+2], "mmc_sectors"),
                         retries=s["retries"], fallback_rows=s["fallback_rows"], check_s=t["check_s"],
                         wait_s=s["wait_s"], read_s=s["read_s"], matvec_s=s["matvec_s"],
                         token=reference[0][i].split()[1], logits=t["logits"]))
    dev = r.delta(snap[0], snap[-1], "mmc_sectors")
    check(sum(x["mmc_sectors"] for x in rows) + r.delta(snap[0], snap[1], "mmc_sectors") == dev,
          "device total")
    first, total = D(done["first_token_s"]), D(done["total_s"])
    check(0 < D(steps[0]["elapsed"]) <= first < total and
          sum(D(s["elapsed"]) for s in steps[1:]) <= total-first+D(".002") and
          int(r.single(raw, "exit")["epoch"]) - int(case["epoch"]) + 1 >= total, "board timer")
    request = dict(prompt=N, outputs=G, first_s=first, total_s=total, peak_rss_mib=done["peak_rss_mib"],
                   estimate_bytes=ready["estimate"], matrix_bytes=plan["planned"], gap_bytes=plan["gap"],
                   mmc_sectors=dev, mmc_mib=D(dev)/2048, **{k: r.delta(snap[0], snap[-1], k)
                   for k in ("pswpin", "pswpout", "oom_kill", "mmc_written")})
    return {"request.csv": as_csv([request]), "phases.csv": as_csv(rows),
            "layers.csv": as_csv(layer_table(layers))}


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path, help="check only the two RV32 reference logs in this folder")
    mode.add_argument("--session", type=Path, help="verify a new A7 capture without writing")
    mode.add_argument("--emit", action="store_true", help="create new CSVs without overwriting")
    mode.add_argument("--seal", action="store_true", help="create a new manifest without overwriting")
    opt = parser.parse_args()
    folder = DATA / "raw"
    reference = verify_reference(opt.reference or folder / "rv32")
    print("RV32 B6 and one-pass agree on tokens, top five and checksums:", reference[1])
    if opt.reference:
        return
    if opt.session:
        for table in verify_board(opt.session, reference).values():
            print(table, end="")
        return
    for name, data in verify_board(folder, reference).items():
        path = DATA / name
        if opt.emit and not path.exists():
            with path.open("x") as f:
                f.write(data)
        check(path.read_bytes() == data.encode(), name)
    sums = DATA / "SHA256SUMS"
    # A later board group can still be running when the report first uses this table.
    if opt.emit and not (DATA / "SHA256SUMS").exists():
        print("Verified derived tables. Sealing is a separate step.")
        return
    paths = {r.RECORD / "SHA256SUMS", r.DATA / "SHA256SUMS"}
    for base in (DATA, HERE):
        paths.update(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts and
                     p.name not in ("SHA256SUMS", ".DS_Store"))
    body = "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    if opt.seal:
        with sums.open("x") as f:
            f.write(body)
    if not opt.emit or sums.exists():
        check(sums.read_text() == body, "handoff evidence")
    print("A7 handoff, three raw outputs, requests, hit totals and SD digests verified.")


if __name__ == "__main__":
    main()
