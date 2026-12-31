"""Read-slot lower bound from the card's two possible logical runs, without timing a new kernel."""
from pathlib import Path
import sys

import estimate
from replay import account, check, fields
from bounds import as_csv

ROOT=Path(__file__).resolve().parents[2]
CARD=ROOT/"results/20261230-sd/raw/storage-path.txt"
DATA=ROOT/"results/20261230-sector"
g=estimate.g
B=g.SECTOR
R=g.REQUEST//B
S=g.SLOT//B


def breaks(log):
    """Mapping counters retain the longest run, not which one came first."""
    q={r["key"]:int(r["value"]) for r in fields(log,"queue")}
    f,=[r for r in fields(log,"file") if r["name"]=="compact"]
    m,=[r for r in fields(log,"map") if r["name"]=="compact"]
    unit=int(f["statfs_unit"])
    total,longest=int(m["clusters"]),int(m["longest_clusters"])
    check(m["state"]=="ok" and m["contiguous_runs"]=="2" and
          total==g.ceil(int(f["bytes"]),unit) and unit%B==0 and
          total/2<=longest<total and int(m["block"])==q["logical_block_size"]==B and
          q["max_sectors_kb"]*1024==g.REQUEST and q["max_hw_sectors_kb"]*1024>=g.REQUEST,
          "exFAT allocation / queue geometry")
    return [(count,count*unit//B) for count in sorted({longest,total-longest})]


def data_requests(start,end,boundary):
    """One unmerged synchronous read, with a discontinuity in file-sector address space."""
    check(0<=start<end,"sector range")
    if start<boundary<end:
        return g.ceil(boundary-start,R)+g.ceil(end-boundary,R)
    return g.ceil(end-start,R)


def capacity(calls,requests,limit,per_request=R):
    """Maximum covered sectors if at most 'limit' fit per call and no request spans two calls."""
    check(calls>=0 and requests>=0 and limit>0 and per_request>0,"dimensions")
    whole,tail=divmod(limit,per_request)
    full=min(calls*whole,requests)
    return full*per_request+min(calls,requests-full)*tail


def pieces(lo,hi,slot):
    for a in range(lo,hi,slot):
        yield a,min(a+slot,hi)


def matrix(t):
    check(t["wire_start"]%B==t["end_byte"]%B==0,"aligned")
    return t["wire_start"]//B,t["end_byte"]//B


def slot_proof(vocab,count,boundary):
    """One tensor alone rules out every smaller sector-aligned fixed capacity."""
    lo,hi=matrix(vocab)
    n=g.ceil(hi-lo,S)
    current=list(pieces(lo,hi,S))
    achieved=sum(data_requests(a,b,boundary) for a,b in current)
    check(achieved==data_requests(lo,hi,boundary),"slot hits vocab request floor")
    suffix=max(lo,boundary)
    check(suffix<hi,"unexpected break after vocabulary")
    before=suffix-lo
    needed=hi-suffix
    # At least this many prefix-only calls, allowing a call to straddle the two runs.
    calls=n-before//(S-1)
    budget=achieved-g.ceil(before,R)
    bound=capacity(calls,budget,S-1)
    check(bound<needed and capacity(n,achieved,S)>=hi-lo,"slot minimality")
    return dict(first_clusters=count,vocab_sectors=hi-lo,calls=n,min_requests=achieved,
                prefix_sectors=before,tested_capacity_sectors=S-1,suffix_call_cap=calls,
                suffix_request_cap=budget,suffix_max_sectors=bound,suffix_need_sectors=needed,
                short_sectors=needed-bound,min_slot_bytes=S*B)


def derive():
    alternatives=breaks(CARD.read_text())
    plan,steps=account(2,4)
    detail=[]
    bounds={}
    slots=[]
    for step in steps[1:]:
        ranges=list(estimate.cold(plan,step))
        vocab,=[t for t in ranges if t["tensor"]=="vocab"]
        for count,boundary in alternatives:
            proof=slot_proof(vocab,count,boundary)
            check(bounds.setdefault(count,proof)==proof,"vocabulary changed across steps")
            entry,=[t for t in ranges if matrix(t)[0]<boundary<matrix(t)[1]]
            start,stop=matrix(entry)
            floor=sum(data_requests(*matrix(t),boundary) for t in ranges)
            naive=sum(data_requests(*matrix(t),-1) for t in ranges)
            for slot in (R,2*R,4*R,S,2*S):
                calls=[ab for t in ranges for ab in pieces(*matrix(t),slot)]
                work=sum(b-a for a,b in calls)
                device=sum(data_requests(a,b,boundary) for a,b in calls)
                check(work*B==sum(t["wire_bytes"] for t in ranges) and
                      sum(data_requests(a,b,-1) for a,b in calls)==naive and
                      naive<=floor<=device<=naive+1,"single cut")
                slots.append(dict(pos=step["pos"],first_clusters=count,slot_bytes=slot*B,
                                  pair_bytes=2*slot*B,calls=len(calls),matrix_sectors=work,
                                  fixed_read_min_requests=device))
                if slot==S:
                    check(len(calls)==sum(t["min_calls"] for t in ranges),"call accounting")
                    detail.append(dict(pos=step["pos"],first_clusters=count,cut_file_byte=boundary*B,
                             layer=entry["layer"],matrix=entry["tensor"],left_sectors=boundary-start,
                             right_sectors=stop-boundary,unbroken_min_requests=naive,
                             extent_min_requests=floor,fixed_read_min_requests=device,
                             removable_requests=device-floor,cover_sectors=work))
    return {"extents.csv":detail,"slot-bound.csv":list(bounds.values()),"buffer.csv":slots}


def observed(steps):
    prior=derive()["extents.csv"]
    out=[]
    for row in steps:
        if row["mode"]!="direct" or row["phase"]!="decode":
            continue
        pos=int(row["pos"])
        (requested,cover),={(x["fixed_read_min_requests"],x["cover_sectors"])
                             for x in prior if x["pos"]==pos}
        check(cover*B==row["issued"],"predicted matrix traffic")
        out.append(dict(key=row["key"],pos=pos,bypasses=row["bypasses"],retries=row["retries"],
                        fallback_rows=row["fallback_rows"],fixed_read_min_requests=requested,
                        device_requests=row["mmc_reads"],delta_requests=row["mmc_reads"]-requested,
                        cover_sectors=cover,device_sectors=row["mmc_sectors"],
                        delta_sectors=row["mmc_sectors"]-cover,device_written=row["mmc_written"]))
    return out


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--emit"]):
        raise SystemExit("usage: extents.py [--emit]")
    for name,rows in derive().items():
        data=as_csv(rows)
        dest=DATA/name
        if sys.argv[1:] and not dest.exists():
            with dest.open("x") as f:
                f.write(data)
        check(dest.read_bytes()==data.encode(),"changed "+name)
        if name!="buffer.csv":
            print(data,end="")
