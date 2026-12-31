#!/usr/bin/env python3
"""Verify the separate layer-1 QK, softmax and PV timing, its build and correctness controls."""
from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_sources import matches as matches_build_input

from audit import HERE, ROOT, SOURCES, checks, digest, require
from layers import records, write
from loops import generate

ORDER=("0132","1203","2310","3021")
NAMES=("heads32","group32","heads16","group16")
LENGTHS=(65,256,1024)
TABLES=("samples","medians","pairs")


def check_log(path,reference=None):
    raw=path.read_text()
    setup=records(raw,"setup")
    require(len(setup)==1 and setup[0]["n"]=="1024" and setup[0]["weights"]=="580608",
            "expected one verified first-layer QKV projection")
    require(raw.splitlines()[-1]=="finished samples=48 equal=48","incomplete kernel test")
    refs=records(raw,"ref")
    require([int(row["n"]) for row in refs]==list(LENGTHS) and
            all(0<float(row["relative"])<1 for row in refs),"kernel coverage")
    if reference:
        require(refs==reference,"A7 arithmetic differs from the same RV32 executable under QEMU")
    timings=records(raw,"time")
    orders=[(n,i+1,j+1,NAMES[int(m)]) for n in LENGTHS
            for i,seq in enumerate(ORDER) for j,m in enumerate(seq)]
    require([(int(r["n"]),int(r["round"]),int(r["slot"]),r["kernel"]) for r in timings]==orders,
            "missing or reordered kernel sample")
    for row in timings:
        ref=refs[LENGTHS.index(int(row["n"]))]
        label="fp32" if row["kernel"].endswith("32") else "bf16"
        require(row["hash"]==ref[label] and re.fullmatch("[0-9a-f]{8}",row["hash"]) and
                isfinite(float(row["us"])) and float(row["us"])>0,"invalid kernel result")
    return refs,timings


def build(root,out,calibrate=False):
    folder=root/"kv-index"/"kernel"
    raw=folder/"validation"
    files=checks(raw/"build.txt")
    for name in SOURCES:
        require(digest(ROOT/name)==files[name],name)
    for name in ("micro.c","board.sh","build.sh","shadow.h","loops.py"):
        require(matches_build_input(HERE/name, files[name]),name)
    require(sha256(generate().encode()).hexdigest()==files["loops.h"],"changed timed kernel")
    host=checks(root/"host"/"inputs.sha256")
    for suffix in ("a7q4","a7q4c","a7q4c.sums"):
        require(files["/in/model."+suffix]==host["reference."+suffix],"input weight identity")
    check_log(raw/"asan.txt")
    oracle,_=check_log(raw/"rv32.txt")
    print("Verified host sanitizer and RV32 reference outputs for all four attention kernels")
    if calibrate:
        return
    board=folder/"board"
    log=board/"kv-kernel.txt"
    console=(board/"kv.console").read_text()
    require((board/"kv.rc").read_text().strip()=="0" and
            checks(board/"kv.console")=={"kv-kernel":files["/binout/kv-kernel"],
                                         "kv.sh":files["board.sh"],log.name:digest(log)} and
            "finished samples=48 equal=48" in console,"kernel readback")
    refs,times=check_log(log,oracle)
    medians,pairs=[],[]
    for i,n in enumerate(LENGTHS):
        by_method={}
        for label in NAMES:
            values=[float(x["us"])/1000 for x in times if x["kernel"]==label and int(x["n"])==n]
            require(len(values)==4,"four interleaved trials")
            by_method[label]=values
            medians.append(dict(positions=n,kernel=label,median_ms=round(median(values),6),
                                low_ms=round(min(values),6),high_ms=round(max(values),6),
                                vs_fp32_relative_l2=refs[i]["relative"] if label.endswith("16") else "0"))
        for a,b in [("heads32","group32"),("heads16","group16"),("heads32","heads16"),
                    ("group32","group16"),("heads32","group16")]:
            pct=[100*(y/x-1) for x,y in zip(by_method[a],by_method[b])]
            pairs.append(dict(positions=n,base=a,variant=b,n=len(pct),lower=sum(x<0 for x in pct),
                              paired_pct=round(median(pct),6),min_pct=round(min(pct),6),
                              max_pct=round(max(pct),6)))
    out.mkdir(parents=True,exist_ok=True)
    for filename,data in zip(TABLES,(times,medians,pairs)):
        write(out/(filename+".csv"),data)
    print("Verified 48 real A7 single-layer times and all 6 precision-specific output hashes")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--calibrate",action="store_true")
    a=p.parse_args()
    build(a.root,a.out or a.root/"kv-index"/"kernel",a.calibrate)
