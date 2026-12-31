#!/usr/bin/env python3
"""Derive per-matrix minimum cold sector covers and count fragments at each internal cut."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"storage"))
import geometry as g
from replay import check, account
from bounds import as_csv


def cold(plan,t):
    n=t["pos"]
    check(n>0,"requires a decoded step")
    per_layer=(plan["slab"]-n*1024)//504*504
    keep=[per_layer]*24+[plan["head"]]
    for a in g.tensors():
        i=a["layer"]-1 if a["layer"] else 24
        prior=min(keep[i],a["bytes"])
        keep[i]-=prior
        check(not prior%a["row_bytes"],"full resident rows")
        if prior==a["bytes"]:
            continue
        start=a["file_offset"]+prior
        end=a["file_offset"]+a["bytes"]
        first=start//512*512
        check(not end%512 and 0<=start-first<512, "sector edges")
        fragments=[]
        for cut in range(first+g.SLOT,end,g.SLOT):
            remainder=(cut-start)%a["row_bytes"]
            if remainder:
                fragments.append(remainder)
        yield dict(layer=a["layer"],tensor=a["matrix"],first_byte=start,end_byte=end,
                   wire_start=first,wire_bytes=end-first,payload=end-start,skip=start-first,
                   min_calls=g.ceil(end-first,g.SLOT),bridges=len(fragments),
                   copy_bytes=sum(fragments),max_copy=max(fragments,default=0))
    check(not any(keep),"full cache accounting")


def shape(plan,t,reader):
    expected={"pos":t["pos"],"mode":reader if t["pos"] else "stock"}
    if not t["pos"] or reader=="stock":
        seq=list(g.read_ranges(plan,t))
        expected.update(calls=len(seq),issued_bytes=sum(n for a,n in seq),
                        bridge_count=0,bridge_bytes=0,max_bridge=0)
    else:
        seq=list(cold(plan,t))
        def add(k):
            return sum(item[k] for item in seq)
        check(add("payload")==t["read_bytes"] and add("wire_bytes")==512*g.sectors(
              g.read_ranges(plan,t)) and add("skip")<25*512,"cold lower bound")
        expected.update(calls=add("min_calls"),issued_bytes=add("wire_bytes"),
                        bridge_count=add("bridges"),bridge_bytes=add("copy_bytes"),
                        max_bridge=max(v["max_copy"] for v in seq))
    return {k:str(v) for k,v in expected.items()}


def example():
    rows=[]
    for p,outputs in ((2,4),(64,2),(241,3),(512,2),(1023,2)):
        plan,steps=account(p,outputs)
        for step in steps[1:]:
            extract=shape(plan,step,"direct")
            rows.append(dict(prompt=p,position=step["pos"],payload=step["read_bytes"],
                             bytes_above_payload=int(extract["issued_bytes"])-step["read_bytes"],
                             calls=extract["calls"],carried=extract["bridge_bytes"],
                             max_carried=extract["max_bridge"]))
    return as_csv(rows)


if __name__=="__main__":
    print(example(),end="")
