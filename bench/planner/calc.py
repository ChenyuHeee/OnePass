#!/usr/bin/env python3
"""Build or check the offline request calculator using archived integer byte counts."""
from argparse import ArgumentParser
from pathlib import Path
import json

from solve import ROOT, BODY, COUNT, VOCAB, PAGE, LIMIT, BATCH, POOL, read, require
from width import SCRATCH,FIXED,BUDGET

HERE = Path(__file__).resolve().parent


def render(root):
    capacity = read(root/"planner"/"capacity.csv")
    pairs = read(root/"planner"/"switch.csv")
    require([int(r["last_position"]) for r in capacity] == list(range(4,LIMIT+1,4)),
            "capacity order")
    require([int(r["output"]) for r in pairs] == list(range(1,17)) and
            all(r["prompt"]=="2" and r["rounds"]=="4" for r in pairs), "paired evidence")
    widths=[[] for _ in range(LIMIT)]
    for row in read(root/"planner"/"intervals.csv"):
        p=int(row["prompt"])
        decisions=widths[p-1]
        require(int(row["min_output"])==(decisions[-1][0]+1 if decisions else 1),"interval start")
        decisions.append([int(row[k]) for k in ("max_output","width","pool")])
    require(all(group and group[-1][0]==LIMIT-i for i,group in enumerate(widths)),"incomplete widths")
    data = dict(body=BODY*COUNT, vocab=VOCAB, pool=POOL, batch=BATCH, widths=widths,
                budget=BUDGET,fixed=FIXED,scratch=SCRATCH,
                page=PAGE, layers=COUNT, limit=LIMIT,
                cap=[[int(r[k]) for k in ("b6_cached","optimal_cached","b6_peak","page_peak")]
                     for r in capacity],
                pairs=[[int(r["b6_first_faster"]),*[float(r[k]) for k in ("delta_s","min_s","max_s")]]
                       for r in pairs])
    template = (HERE/"reader.html.in").read_text()
    require(template.count("@@PLAN@@")==1,"missing template tag")
    return template.replace("@@PLAN@@",json.dumps(data,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--verify",action="store_true")
    g.add_argument("--out",type=Path)
    args=p.parse_args()
    report=args.out or args.root/"planner"/"report.html"
    output=render(args.root)
    if args.verify:
        require(report.read_bytes()==output.encode(),"planner calculator differs from source tables")
        print("Verified the offline request calculator against the capacity and paired timing tables")
    else:
        report.write_text(output,encoding="utf-8")
        print(report)
