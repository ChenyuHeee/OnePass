"""Estimate reader CPU cost before the six A7 runs and report signed deviations afterwards."""
from decimal import Decimal as D
from pathlib import Path
import csv
import sys

import estimate
from replay import account, check
from hardware import design
from bounds import as_csv

ROOT=Path(__file__).resolve().parents[2]
CARD=ROOT/"results/20261230-sd"
DATA=ROOT/"results/20261230-sector"


def schedule():
    hw=design()
    cap=hw["request_bytes"]
    slot=estimate.g.SLOT
    check(cap==65536 and slot==8*cap and hw["block_bytes"]==512,"queue limits")
    plan,steps=account(2,4)
    result=[]
    for step in steps[1:]:
        cover=list(estimate.cold(plan,step))
        issued=sum(item["wire_bytes"] for item in cover)
        # No request can return more than cap bytes. A second value assumes
        # that different synchronous pread calls cannot merge at the device.
        minimum=estimate.g.ceil(issued,cap)
        split_min=sum(estimate.g.ceil(item["wire_bytes"],cap) for item in cover)
        stream=estimate.shape(plan,step,"direct")
        check(minimum<=split_min<=8*int(stream["calls"]) and issued==int(stream["issued_bytes"]),
              "request lower bounds")
        result.append(dict(pos=step["pos"],matrix_bytes=step["read_bytes"],cover=issued,
                     calls=stream["calls"],bridges=stream["bridge_count"],copied=stream["bridge_bytes"],
                     min_requests=minimum,unmerged_min_requests=split_min,
                     raw_clock_s=f"{D(issued)/hw['raw_bytes_per_s']:.6f}"))
    return result


def projected():
    # Only the two fully verified paired readings of identical aligned ranges.
    with (CARD/"read.csv").open() as inp:
        controls={(v["turn"],v["design"]):v for v in csv.DictReader(inp) if v["design"] in ("aligned","direct")}
    check(len(controls)==4,"no pair of controls")
    issued=sum(t["cover"] for t in schedule())
    moments=[]
    for i in ("1","2"):
        a,d=controls[i,"aligned"],controls[i,"direct"]
        check(a["calls"]==d["calls"]=="65" and a["bytes"]==d["bytes"]=="33546240" and
              a["mmc_written"]==d["mmc_written"]==a["advice_errors"]==d["advice_errors"]=="0",
              "control window")
        scale=D(issued)/D(a["bytes"])
        regular,fast=scale*D(a["cpu_s"]),scale*D(d["cpu_s"])
        moments.append(dict(turn=i,decode_cover=issued,reference_bytes=a["bytes"],
                       cpu_aligned_s=a["cpu_s"],cpu_direct_s=d["cpu_s"],
                       predicted_framed_cpu_s=f"{regular:.6f}",predicted_direct_cpu_s=f"{fast:.6f}",
                       predicted_cpu_saving_s=f"{regular-fast:.6f}"))
    return moments


def compare(records):
    out=[]
    for row in projected():
        t=row["turn"]
        a,d=records["f"+t],records["d"+t]
        check(a["decode_issued"]==d["decode_issued"]==row["decode_cover"], "forecast range")
        diff=D(row["predicted_cpu_saving_s"])
        observed=D(a["decode_worker_cpu_s"])-D(d["decode_worker_cpu_s"])
        wall=D(a["decode_s"])-D(d["decode_s"])
        valid=min(a["decode_worker_cpu_s"],d["decode_worker_cpu_s"])>=0 and not d["bypasses"]
        out.append(dict(turn=t,usable_cpu_pair=int(valid),predicted_cpu_saving_s=diff,
                   observed_cpu_saving_s=observed if valid else "",
                   cpu_observed_minus_predicted_s=observed-diff if valid else "",
                   observed_elapsed_saving_s=wall,
                   observed_wait_saving_s=D(a["decode_wait_s"])-D(d["decode_wait_s"]),
                   extra_elapsed_saving_vs_cpu_s=wall-observed if valid else ""))
    return out


if __name__=="__main__":
    emit=sys.argv[1:]==["--emit"]
    if sys.argv[1:] and not emit:
        raise SystemExit("usage: forecast.py [--emit]")
    for file,rows in (("schedule.csv",schedule()),("forecast.csv",projected())):
        text=as_csv(rows)
        dest=DATA/file
        if emit and not dest.exists():
            with dest.open("x") as f:
                f.write(text)
        check(dest.read_bytes()==text.encode(),"changed prediction "+file)
        print(text,end="")
