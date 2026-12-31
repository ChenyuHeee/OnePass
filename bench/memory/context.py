#!/usr/bin/env python3
"""Full-model B6 stress: actually write positions 0..1023, including one decode."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import subprocess
from analyze import extract, one, require
from host import digest, signature

MIB = 1024 * 1024
STEPS = 1024
PATTERN = "12522 5193 264 882 11 1052 572 264".split()
# All accepted cases reserve 64 MiB for the combination of weights and KV.
CASES = [("static", "B4", 40), ("paged", "B6", 40), ("elastic", "B6", 64)]


def analyze(folder):
    summary, timeline = [], []
    expected = None
    for name, policy, cap in CASES:
        log = (folder/(name+".txt")).read_text()
        plan = one(log, "plan")
        require(plan["policy"] == policy and int(plan["estimate"]) <= 80*MIB, "wrong plan")
        require(int(plan["pool_bytes"]) == (64*MIB if policy == "B6" else 0), "wrong pool")
        sign = signature(log)
        if expected is None:
            expected = sign
        require(len(sign[0]) == len(sign[1]) == 2 and sign == expected, "logit mismatch")
        phases = extract(log, "prefill") + extract(log, "decode")
        events = extract(log, "traffic")
        require(len(phases) == len(events) == 129, "incomplete inference")
        used = evicted = reads = 0
        cached = int(plan["cache_payload"])
        for i, (step, event) in enumerate(zip(phases, events)):
            require(int(step["pos"]) == int(event["pos"]) == used, "position mismatch")
            require(int(step["input"]) == (8 if i < 127 else 7 if i == 127 else 1), "batch")
            used += int(step["input"])
            require(int(event["kv_used"]) == used*24576, "KV coverage")
            kv = (used+3)//4*98304 if policy == "B6" else 24*MIB
            require(int(event["kv_pool"]) == (kv if policy == "B6" else 0), "KV page")
            hit = int(event["hit_bytes"])
            require(hit == int(event["cached"]) <= min(cached, cap*MIB, 64*MIB-kv), "cache")
            require(hit+int(event["read_bytes"]) == (201277440 if i < 127 else 277853184), "bytes")
            require(int(event["evicted"]) >= evicted, "eviction count")
            require((int(event["evicted"]) > evicted) == (hit < cached), "invalid eviction")
            cached, evicted = hit, int(event["evicted"])
            reads += int(event["read_bytes"])
            timeline.append(dict(case=name, positions=used, valid_kv_bytes=used*24576,
                                 reserved_kv_bytes=kv, cached_bytes=hit, evicted=evicted,
                                 matrix_read_bytes=int(event["read_bytes"])))
        require(used == STEPS and ((evicted > 0) == (name == "elastic")), "stress coverage")
        done = one(log, "done")
        summary.append(dict(case=name, policy=policy, cache_cap_mib=cap,
                            init_cached_bytes=int(plan["cache_payload"]), final_cached_bytes=cached,
                            evicted=evicted, matrix_read_bytes=reads,
                            preload_bytes=int(plan["preload_bytes"]), peak_rss_mib=done["peak_rss_mib"],
                            first_s=done["first_token_s"], total_s=done["total_s"]))
    require(summary[0]["matrix_read_bytes"] == summary[1]["matrix_read_bytes"] >
            summary[2]["matrix_read_bytes"], "expected same-cap control and lower elastic traffic")
    for target, rows in [("summary.csv",summary), ("growth.csv",timeline)]:
        with open(folder/target, "w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Validated all 1,024 written positions, monotonic page growth and matching logits")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--runner", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    target = args.directory
    if args.runner or args.model:
        if not (args.runner and args.model):
            p.error("provide both --runner and --model or omit both to verify existing records")
        target.mkdir(parents=True, exist_ok=False)
        files = [args.runner, args.model, Path(str(args.model)+".sums")]
        (target/"inputs.sha256").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files))
        prompt = (PATTERN * (STEPS//len(PATTERN)))[:-1]
        for name, policy, cap in CASES:
            cmd = [str(args.runner.resolve()), "--profile", "--ctx", "1024", "--batch", "8",
                   "--new", "2", "--budget-mib", "80", "--tile-kib", "512", "--policy", policy,
                   "--cache-mib", str(cap)]
            if policy == "B6":
                cmd += ["--pool-kib", "65536"]
            print("starting", name, flush=True)
            with open(target/(name+".txt"), "xb") as log:
                subprocess.run([*cmd, str(args.model), *prompt], stdout=log, stderr=subprocess.STDOUT,
                               timeout=3600, check=True)
    analyze(target)


if __name__ == "__main__":
    main()
