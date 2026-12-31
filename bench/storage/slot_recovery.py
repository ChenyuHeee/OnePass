#!/usr/bin/env python3
"""Where were rows re-read? Count row starts seen by each buffer, not just failure coordinates."""
from collections import Counter, defaultdict
from pathlib import Path
from argparse import ArgumentParser
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/"results/20261226"
sys.path.insert(0,str(HERE.parent/"memory"))
sys.path.insert(0,str(ROOT/"onepass"))
from detail import phase_plan, tiles_from
from analyze import fields, one
from replay import check
from bounds import as_csv

# Pick nested, page-sized physical distances. No change to reliability policy.
BANDS=(4096,8192,16384,32768,65536,524288)


def region(src,slot):
    return "buffered-sync" if src=="read" and slot==-1 else "slot-"+str(slot) if src=="read" else src


def inspect(path,tiles,exposures,failures,per_file):
    text=path.read_text()
    plan=one(text,"plan")
    tag=one(text,"case").get("tag","long6first")
    policy=plan["policy"]
    events=[]
    pending=None
    i=0
    for line in text.splitlines():
        if line.startswith("retrying weight tile at offset "):
            pending=int(line.split()[-1])
        if line.startswith("retry_row "):
            check(pending is not None,"row outside tile")
            events.append((pending,fields(line)))
        if not line.startswith("traffic "):
            continue
        t=fields(line)
        pattern=phase_plan(tiles,policy,"logits" in t,int(t["cached"]),i==0 and plan["fill"]=="first",tag)
        check(sum(x[0]["bytes"] for x in pattern.values() if x[3])==int(t["hit_bytes"]),"cache coverage")
        check(sum(x[0]["bytes"] for x in pattern.values() if not x[3])==
              int(t["read_bytes"])+int(t["mapped_bytes"]),"read coverage")
        for tile,slot,src,_ in pattern.values():
            exposures[region(src,slot),tile["bytes"]//tile["rows"],tile["rows"]]+=1
        for off,e in events:
            tile,slot,src,_=pattern[off]
            stride=tile["bytes"]//tile["rows"]
            row=int(e["row"])-tile["row"]
            check(int(e["slot"])==slot and e["from"]==src and 0<=row<tile["rows"] and
                  off+row*stride==int(e["canonical"]),"retry location")
            fails=region(src,slot)
            failures[fails,row*stride]+=1
            per_file[fails].add(path.name)
        pending=None
        events=[]
        i+=1
    check(not events and i==text.count("traffic pos="),"unassociated rows")
    return i


def summarize(paths,label,tiles):
    exposures=Counter()
    failures=Counter()
    affected=defaultdict(set)
    n=sum(inspect(file,tiles,exposures,failures,affected) for file in paths)
    output=[]
    for name in sorted(set(k[0] for k in exposures)):
        for lim in BANDS:
            seen=sum(uses*min((lim+stride-1)//stride,rows)
                     for (which,stride,rows),uses in exposures.items() if which==name)
            calls=sum(count for (which,off),count in failures.items() if which==name and off<lim)
            total=sum(count for (which,off),count in failures.items() if which==name)
            check(calls<=seen and seen>0,"opportunity count")
            output.append(dict(population=label,files=len(paths),phases=n,source=name,
                          start_lt_bytes=lim,rows_checked=seen,rows_recovered=calls,
                          recovered_all=total,files_with_any=len(affected[name]),
                          per_million=f"{1e6*calls/seen:.6f}"))
    return output,n,sum(failures.values())


def summary(extra=()):
    tiles=tiles_from(OLD/"tiles.csv")
    population=sorted((OLD/"board").glob("*.txt"))
    result,n,errors=summarize(population,"historical",tiles)
    check((len(population),n,errors)==(70,451,1098),"historical coverage")
    for file in extra:
        result.extend(summarize([file],file.stem,tiles)[0])
    return as_csv(result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="*")
    a=parser.parse_args()
    print(summary(a.files),end="")
