#!/usr/bin/env python3
"""Produce the offline per-layer comparison from the archived tables."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json

HERE=Path(__file__).resolve().parent


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def render(folder):
    def read(name):
        return records(folder/(name+".csv"))

    def num(f):
        return float(f) if f else None

    def group(source,keys,values):
        result={}
        for row in source:
            key="-".join(row[k] for k in keys)
            target=result.setdefault(key,[])
            if int(row["layer"])!=len(target)+1:
                raise ValueError("missing layer")
            target.append([num(row[k]) for k in values])
        if not result or any(len(x)!=24 for x in result.values()):
            raise ValueError("incomplete layers")
        return result
    allocation=group(read("weights/by-layer"),["positions","storage"],
                     ["stripe_streamed","bytes_streamed","kv_bytes"])
    board=[x for x in read("layer-board") if x["tag"] in ("deep4","deep6")]
    repeats={int(row["repeats"]) for row in board}
    if len(repeats)!=1:
        raise ValueError("unpaired measurements")
    steps=group(board,
                ["tag"],["streamed","median_s","min_s","max_s","kv_used","kv_reserved"])
    keys=["bf16_match","bf16_delta_nll","blocks_match","blocks_delta_nll",
          "rows_k_blocks","rows_mass","shared_k_blocks","shared_mass","rows_recall","shared_recall"]
    index=group(read("layer-index"),["case"],keys)
    distributions={r["positions"]+"-"+r["storage"]:
                   [int(r[k]) for k in ("cached","kv_used","kv_reserved","streamed",
                                         "stripe_segments","bytes_segments","stripe_range","bytes_range")]
                   for r in read("weights/distribution") if r["positions"]+"-"+r["storage"] in allocation}
    checks=[[r["case"],r["trial"],int(r["steps"]),int(r["free_prefix"]),float(r["delta_nll"]),
             int(r["forced_match"]),int(r["last_saved"])]
            for r in read("holdout") if r["trial"]!="control"]
    plans=[[x["case"],x["method"],int(x["r"]),int(x["k"]),float(x["k_block"]),
            float(x["mass"]),float(x["recall"])] for x in read("plans")]
    quality=[[x["case"],x["method"],int(x["r"]),int(x["k"]),int(x["free_prefix"]),
              int(x["steps"]),float(x["delta_nll"])] for x in read("quality") if x["r"]]
    split=group(read("split/by-layer"),["trial"],["cached","K_bytes","V_bytes"])
    rank={(r["kind"],int(r["layer"])):float(r["mean_kl"]) for r in read("split/ranking")}
    scores=[[rank["K",i],rank["V",i]] for i in range(1,25)]
    cohorts={g:{r["trial"]:[float(r["mean_kl"]),float(r["mean_tv"]),int(r["forced_match"]),
                            int(r["steps"]),int(r["free_complete"]),int(r["cases"]),
                            int(r["cached"]),int(r["kv_pool"]),int(r["read_bytes"]),int(r["evicted"])]
                for r in read("split/summary") if r["group"]==g}
             for g in ("evaluation","calibration")}
    if len(split)!=8 or any(set(g)!=set(split) for g in cohorts.values()):
        raise ValueError("incomplete per-layer precision comparison")
    for name,arr in split.items():
        totals=[int(sum(row[0] for row in arr)),int(sum(row[1]+row[2] for row in arr))]
        if any(g[name][6:8]!=totals for g in cohorts.values()):
            raise ValueError("incorrect byte totals")
    perf=[]
    if (folder/"kernel"/"medians.csv").is_file():
        medians=read("kernel/medians")
        for n in ("65","256","1024"):
            values={x["kernel"]:float(x["median_ms"]) for x in medians if x["positions"]==n}
            perf.append([int(n),*[values[m] for m in ("heads32","group32","heads16","group16")]])
    if len(allocation)!=18 or len(distributions)!=18 or len(index)!=4 or len(checks)!=8 or len(steps)!=2:
        raise ValueError("incomplete per-layer data")
    payload=dict(allocation=allocation,steps=steps,repeats=repeats.pop(),index=index,d=distributions,checks=checks,
                 plans=plans,quality=quality,perf=perf,split=split,scores=scores,cohorts=cohorts)
    text=(HERE/"reader.html.in").read_text()
    if not perf:
        start=text.index('<section id="probe"')
        text=text[:start]+text[text.index("<footer>",start):]
    if text.count("@@TABLES@@")!=1:
        raise ValueError("wrong number of data placeholders")
    return text.replace("@@TABLES@@", json.dumps(payload,separators=(",",":"),
                                                allow_nan=False).replace("<",r"\u003c"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    (a.out or a.folder/"report.html").write_text(render(a.folder))
