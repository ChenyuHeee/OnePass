#!/usr/bin/env python3
"""Within-round comparisons and diagnostics on verified A7 runs, without pooling workloads."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, pstdev
import csv
import math

from analyze import SUITES, SUSTAIN, require, write_table
from detail import tiles_from

PAIRS = {
    "core": [
        ("B0","B1"), ("B1","B2"), ("B0","B2"), ("B2","B3"), ("B2","B4"),
        ("B0","B4"), ("B3","B4"), ("B4","B5"), ("B4","B6"),
    ],
    # Core B3 eager was measured in a separate block. It has no paired x round.
    "extra": [("chunk","first"), ("long4","long8"), ("long6","long6first")],
    "matched": [("wide4","wide6c"), ("wide6c","wide6"), ("wide4","wide6")],
    "deep": [("deep4","deep6")],
    "sustain": [
        ("seq2","seq3"), ("seq2","seq4first"), ("seq2","seq6first"),
        ("seq3","seq4first"), ("seq3","seq6first"), ("seq4first","seq6first"),
    ],
}
METRICS = ("first_s","decode_s","total_s","peak_rss_mib","mmc_mib","decode_mmc_mib")
TABLES = ("effects","balance","row-checks","generation","generation-pairs","positions")


def load(path):
    with path.open(newline="") as data:
        return list(csv.DictReader(data))


def rounded(x):
    return round(x,6)


def positions(runs,phases):
    """One row per forward-pass boundary, with actual static or paged KV reservations."""
    files = defaultdict(set)
    by_step = defaultdict(list)
    for r in runs:
        files[r["tag"]].add(r["file"])
    for p in phases:
        by_step[p["tag"],int(p["pos"])].append(p)
    rows = []
    for (tag,pos),group in sorted(by_step.items()):
        require(len(group)==len(files[tag]) and {p["file"] for p in group}==files[tag],
                "incomplete step repeats")
        step = dict(tag=tag,pos=pos,positions=pos+int(group[0]["input"]),runs=len(group))
        for key in ("phase","input","cached_bytes","kv_used","kv_reserved_bytes","evicted",
                    "read_bytes","mapped_bytes","hit_bytes","logits"):
            require(len({p[key] for p in group})==1,"different step "+key)
            step[key] = group[0][key]
        require(step["positions"]*24576==int(step["kv_used"])<=int(step["kv_reserved_bytes"]),
                "step KV reservation")
        for key in ("elapsed","matvec_s","wait_s","check_s","mmc_mib","rss_kib"):
            step[key] = rounded(median(float(p[key]) for p in group))
        rows.append(step)
    return rows


def contrasts(runs):
    by_suite = defaultdict(dict)
    all_suites = {**SUITES,**SUSTAIN}
    for item in runs:
        suite,rd,tag = item["file"][:-4].split("-")
        prefix,tags = all_suites[suite]
        require(tag==item["tag"] and tag in tags and rd.startswith(prefix), "experiment label")
        require((rd,tag) not in by_suite[suite], "duplicate within-round measurement")
        by_suite[suite][rd,tag] = item
    rows = []
    for suite,table in by_suite.items():
        rounds = sorted({rd for rd,tag in table})
        require(len(table)==len(rounds)*len(all_suites[suite][1]), "incomplete round")
        for base,variant in PAIRS[suite]:
            for key in METRICS:
                pairs = [(float(table[rd,base][key]), float(table[rd,variant][key])) for rd in rounds]
                require(all(a>0 and b>0 and math.isfinite(a+b) for a,b in pairs), "invalid metric")
                effects = [100*(b/a-1) for a,b in pairs]
                rows.append(dict(suite=suite,base=base,variant=variant,metric=key,n=len(pairs),
                    lower=sum(b<a for a,b in pairs),tied=sum(b==a for a,b in pairs),
                    paired_delta=rounded(median(b-a for a,b in pairs)),
                    paired_pct=rounded(median(effects)),min_pct=rounded(min(effects)),
                    max_pct=rounded(max(effects))))
    return rows


def prefix_pairs(series):
    """Compare elapsed prefixes within the same rotation. A prefix is not an independent run."""
    rows = []
    for suite,group in series.items():
        for base,variant in PAIRS[suite]:
            rounds = sorted(group[base])
            require(rounds==sorted(group[variant]), "unmatched prefix rounds")
            lengths = {len(group[tag][rd]) for tag in (base,variant) for rd in rounds}
            require(len(lengths)==1,"different generation lengths")
            for pos in range(lengths.pop()):
                deltas = [group[variant][rd][pos]-group[base][rd][pos] for rd in rounds]
                rows.append(dict(suite=suite,base=base,variant=variant,generated=pos+1,
                    rounds=len(rounds),lower=sum(t<0 for t in deltas),tied=sum(t==0 for t in deltas),
                    delta_s=rounded(median(deltas)),min_s=rounded(min(deltas)),max_s=rounded(max(deltas))))
    return rows


def diagnostics(runs, phases, layers, errors, tiles):
    group = defaultdict(list)
    for r in runs:
        group[r["tag"]].append(r)
    per_run, per_step, per_tag = defaultdict(list),defaultdict(list),defaultdict(list)
    for p in phases:
        per_run[p["file"]].append(p)
    for layer in layers:
        per_step[layer["file"],layer["pos"]].append(layer)
    for e in errors:
        per_tag[e["tag"]].append(e)
    require(set(per_run)=={r["file"] for r in runs} and per_tag.keys()<=group.keys(),
            "unmatched input records")
    require(set(per_step)=={(r["file"],r["pos"]) for r in phases}, "unmatched layers")
    full = sum(t["rows"] for t in tiles)
    partial = sum(t["rows"] for t in tiles if t["layer"])
    require((full,partial)==(456064,304128),"matrix row counts")
    balance, checks, generation = [],[],[]
    series = defaultdict(lambda:defaultdict(dict))
    for tag,items in sorted(group.items()):
        spreads,cv,no_first,mmc = [],[],[],[]
        checked = 0
        totals = defaultdict(list)
        counts = Counter()
        for item in items:
            file = item["file"]
            elapsed = float(item["first_s"])
            suite,rd,_ = file.split("-")
            trace = series[suite][tag][rd] = [elapsed]
            totals[1].append(elapsed)
            steps = 0
            for p in per_run[file]:
                require(p["tag"]==tag,"unexpected phase tag")
                checked += full if p["logits"] else partial
                counts["failures"] += int(p["retry_rows"])
                counts["retries"] += int(p["retries"])
                counts["fallback"] += int(p["fallback_rows"])
                if p["phase"]!="decode":
                    continue
                steps += 1
                elapsed += float(p["elapsed"])
                trace.append(rounded(elapsed))
                totals[steps+1].append(elapsed)
                detail = per_step[file,p["pos"]]
                require([int(row["layer"]) for row in detail]==list(range(1,25)), "layer ordering")
                t = [float(row["elapsed_s"]) for row in detail]
                require(min(t)>0 and abs(sum(t)+float(p["vocab_s"])-float(p["elapsed"]))<0.002,
                        "decode timing decomposition")
                spreads.append(max(t)-min(t))
                cv.append(100*pstdev(t)/mean(t))
                no_first.append(100*pstdev(t[1:])/mean(t[1:]))
                mmc.append(int(p["mmc_reads"]))
            # The runner logs and takes snapshots outside the measured decode loop.
            require(steps and elapsed<=float(item["total_s"])+0.001*(steps+1), "cumulative time")
        for n,times in sorted(totals.items()):
            require(len(times)==len(items), "unequal number of generated tokens")
            generation.append(dict(tag=tag,generated=n,runs=len(times),
                first_plus_decode_s=rounded(median(times)),min_s=rounded(min(times)),max_s=rounded(max(times))))
        balance.append(dict(tag=tag,runs=len(items),decode_steps=len(spreads),
            layer_spread_s=rounded(median(spreads)),layer_cv_pct=rounded(median(cv)),
            layers_2_to_24_cv_pct=rounded(median(no_first)),mmc_reads=median(mmc)))
        bad = per_tag[tag]
        require(len(bad)==counts["failures"],"recovery rows")
        offsets = Counter(e["canonical"] for e in bad)
        source = Counter(e["source"] for e in bad)
        checks.append(dict(tag=tag,runs=len(items),matrix_row_visits=checked,
            suspect_rows=len(bad),per_million=rounded(1e6*len(bad)/checked),
            distinct_canonical=len(offsets),max_occurrences=max(offsets.values(),default=0),
            mmap=source["mmap"],read=source["read"],resident=source["cache"],
            hit=sum(int(e["cache_hit"]) for e in bad),retries=counts["retries"],
            fallback_rows=counts["fallback"]))
    return balance,checks,generation,prefix_pairs(series)


def build(root, out):
    parts = [root]
    if (root/"sustained"/"runs.csv").is_file():
        parts.append(root/"sustained")
    def read(name):
        return [row for folder in parts for row in load(folder/(name+".csv"))]
    runs = read("runs")
    errors = [e for folder in parts if (folder/"recoveries.csv").exists()
              for e in load(folder/"recoveries.csv")]
    phases = read("phases")
    records = diagnostics(runs,phases,read("layers"),errors,tiles_from(root/"tiles.csv"))
    out.mkdir(parents=True,exist_ok=True)
    for table,items in zip(TABLES,(contrasts(runs),*records,positions(runs,phases))):
        write_table(out/(table+".csv"),items)
    print(f"{len(runs)} runs, {len(errors)} suspect matrix rows, "
          f"{sum(r['matrix_row_visits'] for r in records[1])} logical matrix row visits")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    build(args.root,args.out or args.root/"analysis")
