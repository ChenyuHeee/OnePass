#!/usr/bin/env python3
"""Separate records for driver demand, foreground wait and SD write traffic in complete requests."""
from argparse import ArgumentParser
from decimal import Decimal as D
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"onboard"))
import review as r
from replay import check, fields, control, onepass
from bounds import as_csv
from hardware import DATA, design

RUNS=(("onepass","pair-new","B"), ("onepass","pair-b6","A"), ("lanes","early-lanes","E"),
      ("onepass","control-scalar","C"), ("lanes","late-lanes","E"), ("onepass","reverse-b6","A"),
      ("onepass","reverse-new","B"), ("row","rowfit-row","F"))


def phases(log, name, program):
    check(control(log)==r.REFERENCE, name+" reference")
    check(r.single(log,"exit")["rc"]=="0",name+" exit")
    if program!="A":
        onepass(log,64,2)
    summary,records,_=r.profile(log,name,program if program!="A" else "b6")
    check(summary["matrix_bytes"]==r.TOTAL["b6" if program=="A" else "new"],name+" model bytes")
    snaps=fields(log,"snapshot")
    raw=design()["raw_bytes_per_s"]
    for label,left,right,rows,wall in (
            ("prefill",snaps[1],snaps[-2],records[:-1],summary["prefill_s"]),
            ("decode",snaps[-2],snaps[-1],records[-1:],summary["decode_s"])):
        def add(key):
            return sum(x[key] for x in rows)
        requests=r.delta(left,right,"mmc_reads")
        sectors=r.delta(left,right,"mmc_sectors")
        writes=r.delta(left,right,"mmc_written")
        check(requests>0 and 0<sectors<=128*requests and sectors==add("mmc_sectors"),"MMC deltas")
        yield dict(run=name,program=program,phase=label,elapsed_s=wall,
                   matrix_bytes=add("matrix_bytes"),read_thread_s=add("read_s"),
                   wait_s=add("wait_s"),wait_pct=f"{100*add('wait_s')/wall:.5f}",
                   check_s=add("check_s"),matvec_s=add("matvec_s"),read_requests=requests,
                   read_sectors=sectors,write_sectors=writes,read_mib=D(sectors)/2048,
                   mean_read_kib=f"{D(sectors)/requests/2:.4f}",
                   fill_pct=f"{100*D(sectors)/requests/128:.3f}",
                   raw_bus_s=f"{D(sectors+writes)*512/raw:.5f}",
                   retries=add("retries"),fallback_rows=add("fallback_rows"))


def summary(partial=False):
    output=[]
    for group,name,program in RUNS:
        folder=ROOT/("results/20261230-"+group)/"raw"
        item=folder/(name+".txt")
        if partial and not item.exists():
            continue
        output.extend(phases(item.read_text(),name,program))
    check(output,"no completed records")
    return as_csv(output)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--preview",action="store_true")
    opt=parser.parse_args()
    body=summary(opt.preview)
    if opt.preview:
        print(body,end="")
    else:
        check((DATA/"phases.csv").read_text()==body,"per-phase device counts")
        print("Driver fills, write counters and wait fractions matched.")
