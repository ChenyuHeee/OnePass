#!/usr/bin/env python3
"""Validate the A7 run matrix before deriving per-run CSVs and medians."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import re
from statistics import mean, median

PROMPT = """12522 5193 264 882 11 1052 572 264 2632 3743 6941 47290 879 10245 311 1486
304 279 13551 13 3776 39698 6556 11 1340 1730 264 13673 22360 3745 1212 279
2310 23268 4916 13 27368 432 572 264 2415 448 264 2518 6774 29388 279 14796
13 47290 19375 264 27874 304 1059 8968 323 738 700 311 1477 279 8177 31626""".split()
CONTINUATION = [264,882,11,279,1879,572,17779,1119,1378,5203,25,279,70530,323,279,898]
SUITES = {"core": ("r", {f"B{i}" for i in range(7)}),
          "extra": ("x", {"first", "chunk", "long4", "long8", "long6", "long6first"}),
          "matched": ("w", {"wide4", "wide6c", "wide6"}),
          "deep": ("h", {"deep4", "deep6"})}
SUSTAIN = {"sustain": ("d", {"seq2", "seq3", "seq4first", "seq6first"})}


def require(test, message):
    if not test:
        raise ValueError(message)


def fields(line):
    return dict(re.findall(r"(\w+)=([^ ]+)", line))


def extract(log, key):
    return [fields(line) for line in log.splitlines() if line.startswith(key+" ")]


def one(log, key):
    rows = extract(log, key)
    require(len(rows) == 1, f"expected one {key}, got {len(rows)}")
    return rows[0]


def read_case(path, *, reference=False):
    log = path.read_text()
    case = one(log, "case")
    tag = case['tag']
    require(("emulated" in case)==reference,"target vs emulated run")
    require(one(log, "exit")["rc"] == "0", "non-zero exit")
    plan, done, ready = [one(log, key) for key in ("plan","done","ready")]
    long = tag.startswith("long")
    wide = tag.startswith("wide")
    deep = tag.startswith("deep")
    sustained = tag.startswith("seq")
    length = 64 if deep else 16 if wide else 8 if long else 2
    args = [line.split()[1:] for line in log.splitlines() if line.startswith("args ")]
    require(len(args)==1 and args[0][-length:]==PROMPT[:length], "prompt mismatch")
    require("--cold" in args[0] and "--profile" in args[0], "not profiled cold")
    pre, dec = extract(log, "prefill"), extract(log, "decode")
    traffic, snap = extract(log, "traffic"), extract(log, "snapshot")
    phases = pre+dec
    n = 16 if sustained else 2 if length > 2 else 3
    batches = 8 if deep else 2 if wide or (long and tag!="long8") else 1
    require(len(dec)==n-1 and len(pre)==batches, "phase count")
    require(int(done["generated"])==n and len(traffic)==len(phases), "incomplete run")
    require([s["phase"] for s in snap]==["start","ready"]+["prefill"]*len(pre)+["decode"]*len(dec),
            "missing memory snapshots")
    policy = tag if re.fullmatch("B[0-6]", tag) else ("B6" if tag.startswith("long6") else "B3")
    if wide or deep:
        policy = "B4" if tag in {"wide4","deep4"} else "B6"
    if sustained:
        policy = "B"+tag[3]
    fill = "first" if tag.endswith("first") else ("chunk" if tag=="chunk" else "eager")
    require(plan["policy"]==policy and plan["fill"]==fill and plan["cold"]=="1", "wrong policy")
    require(ready["format"]=="compact36" and ready["dot"]=="fixed" and ready["tile_kib"]=="512"
            and ready["budget_mib"]=="80" and ready["tile_count"]=="603", "inconsistent design")
    require(ready["batch"]==("8" if deep or wide or tag=="long8" else "4"), "batch mismatch")
    require(ready["context"]==("1024" if deep or wide or tag.startswith("long6") else "32" if sustained else "16"),
            "context mismatch")
    require([int(step["input"]) for step in pre] == [length//len(pre)]*len(pre)
            and all(s["input"]=="1" for s in dec), "batch occupancy")
    require(ready["prefetch"]==("synchronous" if policy in {"B0","B1"} else "double-buffer"),
            "unexpected prefetch")
    tokens = re.findall(r"^TOKEN .+$", log, re.M)
    expected_tokens = ([13,1634] if deep else [448,1059] if wide else
                       [1874,315] if long else CONTINUATION[:n])
    require([int(t.split()[1]) for t in tokens]==expected_tokens,"wrong tokens")
    scores = [t["logits"] for t in traffic if "logits" in t]
    require(len(scores)==n, "missing logit checksums")
    expected_evictions = [0,0,1] if tag.startswith("long6") else [0,1,1] if tag=="wide6" else [0]*len(traffic)
    if tag=="seq6first":
        expected_evictions = [0]*11+[1]*5
    if tag=="deep6":
        expected_evictions = [0,1,1,2,2,3,3,4,4]
    require([int(t["evicted"]) for t in traffic]==expected_evictions, "KV eviction mismatch")
    require(sum(int(s["input"]) for s in pre)==length, "wrong prompt length")
    require([int(s["pos"]) for s in dec]==list(range(length,length+n-1)), "decode position")
    initial = (0 if policy in {"B0","B1","B2"} else 41571648 if tag in {"wide4","wide6c","deep4"}
               else 66731328)
    require(int(plan["cache_payload"])==initial, "initial weight payload")
    expected_pool = 0 if policy!="B6" else (65400*1024 if tag.startswith("long6") else 64*1024**2)
    require(int(plan["pool_bytes"])==expected_pool and int(plan["estimate"])<=80*1024**2, "budget")
    require(int(plan["preload_bytes"])==(0 if fill=="first" else 66843968 if policy=="B3" else initial),
            "preload mismatch")
    at = 0
    for i,(phase,t) in enumerate(zip(phases,traffic)):
        require(phase["pos"]==t["pos"]==snap[i+2]["pos"], "phase position mismatch")
        require(int(t["pos"])==at and ("logits" in t)==(i>=len(pre)-1), "forward pass order")
        at += int(phase["input"])
        require(int(t["advice_errors"])==0, "failed file advice")
        total = sum(int(t[k]) for k in ["read_bytes","mapped_bytes","hit_bytes"])
        require(total==(201277440 if i<len(pre)-1 else 277853184), "matrix coverage")
        if policy == "B0":
            require(int(t["mapped_bytes"])==total, "mapping not used")
        else:
            require(int(t["mapped_bytes"])==0,"unexpected mmap")
        if policy in {"B0","B1","B2"}:
            require(int(t["hit_bytes"])==0,"unexpected cache")
        elif i or fill!="first":
            require(int(t["hit_bytes"])==int(t["cached"]), "missing cache hits")
        require(int(t["kv_used"])==at*24576, "KV coverage")
        require(int(t["kv_pool"])==((at+3)//4*98304 if policy=="B6" else 0), "KV pages")
        freed = (0,361152,722304,1083456,1607616)[expected_evictions[i]]
        require(int(t["cached"])==initial-freed, "unexpected eviction size")
        if policy=="B6":
            require(int(t["kv_pool"])+int(t["cached"])<=int(plan["pool_bytes"]), "pool overflow")
    signature = (tuple(tokens), tuple(scores))
    if reference:
        # QEMU has no target MMC. Its memory and timing must stay out of board tables.
        return None,(length,signature)
    def delta(key, start=0, end=-1):
        return int(snap[end][key])-int(snap[start][key])
    def avg(key, data=dec):
        return round(mean(float(p[key]) for p in data),5)
    result = dict(file=path.name, tag=tag, policy=policy, epoch=case["epoch"],
        first_s=done["first_token_s"], decode_s=avg("elapsed"), total_s=done["total_s"],
        init_s=ready["init_s"], prefill_s=round(sum(float(p["elapsed"]) for p in pre),4),
        peak_rss_mib=done["peak_rss_mib"], peak_pte_kib=max(int(s["VmPTE"]) for s in snap),
        min_available_mib=round(min(int(s["MemAvailable"]) for s in snap)/1024,3),
        mmc_mib=delta("mmc_sectors")/2048, init_mmc_mib=delta("mmc_sectors",0,1)/2048,
        decode_mmc_mib=delta("mmc_sectors",len(pre)+1)/2048/len(dec),
        avg_check_s=avg("check_s",traffic[-len(dec):]), avg_wait_s=avg("wait_s"),
        avg_matvec_s=avg("matvec_s"), avg_vocab_s=avg("vocab_s",traffic[-len(dec):]),
        retries=sum(int(p["retries"]) for p in phases),
        fallback_rows=sum(int(p["fallback_rows"]) for p in phases),
        estimate_mib=round(int(plan["estimate"])/1024**2,5),
        preload_mib=round(int(plan["preload_bytes"])/1024**2,5),
        init_background=delta("pgsteal_kswapd",0,1),
        init_direct=delta("pgsteal_direct",0,1), direct=delta("pgsteal_direct"),
        kswapd=delta("pgsteal_kswapd"), major_faults=delta("pgmajfault"),
        direct_scan=delta("pgscan_direct"), kswapd_scan=delta("pgscan_kswapd"),
        file_refaults=delta("workingset_refault_file"),
        max_sampled_anon_kib=max(int(s["RssAnon"]) for s in snap),
        max_sampled_file_kib=max(int(s["RssFile"]) for s in snap),
        max_sampled_swap_kib=max(int(s["VmSwap"]) for s in snap),
        zram_orig_delta=delta("zram_orig"), zram_compr_delta=delta("zram_compr"),
        zram_used_delta=delta("zram_used"),
        swap_in=delta("pswpin"), swap_out=delta("pswpout"), oom=delta("oom_kill"),
        evicted=traffic[-1]["evicted"], final_cached_bytes=traffic[-1]["cached"])
    return result, (length,signature)


def write_table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    suites = {**SUITES, **SUSTAIN}
    p.add_argument("--suite", nargs="+", choices=sorted(suites), default=["core"])
    p.add_argument("--repeats", type=int, choices=(1,2,3,4), default=3)
    a = p.parse_args()
    results, references, hashes = [], {}, set()
    for label in a.suite:
        prefix,tags = suites[label]
        rounds = [f"{label}-{prefix}{i+1}" for i in range(a.repeats)]
        if label=="deep" and (a.raw/"resume").exists():
            # h1 and h2 are backed by verified SD records; only h3 has a suite exit.
            from resume import build_id, resumed_deep
            require(a.repeats==3 and not any((a.raw/file).exists() for file in ("deep.console","deep.rc")),
                    "ambiguous long prompt session")
            entries = resumed_deep(a.raw)
            hashes.add(build_id(a.raw.parent))
        else:
            console = (a.raw/(label+".console")).read_text()
            require((a.raw/(label+".rc")).read_text().strip()=="0", f"{label} suite exit")
            runner = re.findall(r"^([a-f0-9]{64})  runner$",console,re.M)
            require(len(runner)==a.repeats, "missing or duplicate runner hash")
            hashes.update(runner)
            entries = re.findall(r"^([a-f0-9]{64})  ([a-zA-Z0-9._-]+\.txt)$",console,re.M)
            for marker in ["begin","end"]:
                require(re.findall(rf"^{marker} (\S+) \d+$", console, re.M)==rounds, f"{label}: round {marker}")
        expected_files = {f"{rd}-{tag}.txt":tag for rd in rounds for tag in tags}
        require(len(entries)==len(expected_files) and {name for _,name in entries}==expected_files.keys(),
                f"{label}: incomplete or duplicate cases")
        require({p.name for p in a.raw.glob(label+"-*.txt")}==expected_files.keys(), f"{label}: stray logs")
        for expected, name in entries:
            path = a.raw/name
            require(hashlib.sha256(path.read_bytes()).hexdigest()==expected, f"{name}: raw checksum")
            try:
                row,(length,sign) = read_case(path)
                require(row["tag"]==expected_files[name], "filename vs tag")
                require(references.setdefault((length,len(sign[0])),sign)==sign, "different top five or full logits")
            except Exception as exc:
                raise ValueError(f"{path.name}: {exc}") from exc
            results.append(row)
    require(len(hashes)==1, "different or missing runner hashes")
    require(len({r["file"] for r in results})==len(results), "duplicate run")
    groups = defaultdict(list)
    for r in results:
        groups[r["tag"]].append(r)
    summary = []
    for key,rows in sorted(groups.items()):
        require(len(rows)==a.repeats, f"{key}: expected {a.repeats}, got {len(rows)}")
        item = dict(tag=key,n=len(rows))
        for column in list(rows[0])[4:]:
            values = [float(row[column]) for row in rows]
            item[column] = round(median(values),5)
            if column in {"first_s","decode_s","total_s"}:
                item[column+"_min"], item[column+"_max"] = min(values),max(values)
        summary.append(item)
        print(key, item["n"], item["first_s"], item["decode_s"], item["peak_rss_mib"],item["mmc_mib"])
    a.out.mkdir(exist_ok=True,parents=True)
    write_table(a.out/"runs.csv",sorted(results,key=lambda x:int(x["epoch"])))
    write_table(a.out/"medians.csv",summary)
    print(f"{len(results)} verified board runs, runner {hashes.pop()}")


if __name__=="__main__":
    main()
