#!/usr/bin/env python3
"""Compare two placement contracts by bytes. No inference, fitting or timing."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import io

from replay import ROOT, RESULTS, account, check

DATA=ROOT/"results/onepass"
BASE=DATA/"portable/x86_64"
BODY=24*8386560
ALL=BODY+76575744
CAP=64<<20
STEP=24*1024
ROW=504
WORK=34964
TILE=524160


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def as_csv(rows):
    out=io.StringIO()
    writer=csv.DictWriter(out,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def contract(p,k,g):
    """Previous static policy. Stop counting at g outputs, even if k was chosen for another g."""
    pool=min(CAP,((72<<20)-k*WORK)//4096*4096)
    extra=(p-1)//k
    # Previous positions on all noninitial prefill sweeps sum to extra*p-k*(1+...+extra).
    earlier=extra*(BODY-pool)+STEP*(extra*p-k*extra*(extra+1)//2)
    return bound(p,g)+earlier+(g-1)*(CAP-pool)


def bound(p,g):
    d=g-1
    return ALL+d*(ALL-CAP+STEP*p)+STEP*d*(d-1)//2


def records():
    intervals=read(RESULTS/"planner/intervals.csv")
    known={(int(i["prompt"]),int(i["output"])):i for i in read(RESULTS/"planner/joint.csv")}
    vectors={(int(i["prompt"]),int(i["outputs"])):i for i in read(BASE/"summary.csv")}
    points=set(vectors)|set(known)|{(239,2),(240,2),(512,1),(512,513)}
    h=sha256()
    lower=equal=higher=maxgap=maxstep=0
    worst=None
    prev=(0,0)
    examples=[]
    for row in intervals:
        p,g1,g2,k,b,first,scratch,pool=map(int,row.values())
        check((p,g1)==prev or (p,g1)==(prev[0]+1,1) and (p==1 or prev[1]==1027-p),"length gap")
        check(b==(p-1)//k+1 and first==p-(b-1)*k and 1<=k<=p and scratch==WORK*k and
              pool==min(CAP,((72<<20)-scratch)//4096*4096), "previous partition")
        prev=p,g2+1
        if g1==1:
            # T is rounded up to a complete classifier tile. 96 is 24 aligned layer slabs.
            head=((max(0,p*WORK-(8<<20))+TILE-1)//TILE)*TILE
            body=CAP-head
            slab=body//96*4
            high=max(CAP+WORK,body+p*WORK)
            check(head<=76575744 and slab>=1024*1024 and high<=72<<20,"capacity")
            spent=ALL
        for g in range(g1,g2+1):
            n=p+g-2
            if g>1:
                # The layer's cached prefix ends no later than GATE, where every row is 504 B.
                rows=(slab-n*1024)//ROW
                check(0<=rows<2*896+2*128+4864,"nonuniform prefix")
                hit=head+24*rows*ROW
                slack=CAP-STEP*n-hit
                check(0<=slack<24*ROW,"per-step gap")
                maxstep=max(slack,maxstep)
                spent+=ALL-hit
            limit=bound(p,g)
            old=contract(p,k,g)
            gap=spent-limit
            check(0<=gap<max(1,(g-1)*24*ROW) and limit<=old,"lower bound")
            maxgap=max(maxgap,gap)
            if not worst or gap*worst[3]>limit*worst[2]:
                worst=p,g,gap,limit
            lower+=int(spent<old)
            equal+=int(spent==old)
            higher+=int(spent>old)
            h.update(f"{p} {g} {k} {old} {limit} {spent}\n".encode())
            if (p,g) not in points:
                continue
            plan,_=account(p,g)
            check((spent,gap,head,high)==(plan["planned"],plan["gap"],plan["head"],plan["arena"]),
                  "independent forward reconstruction")
            ref=known.get((p,g))
            if ref:
                check([k,old,limit]==[int(ref[key]) for key in ["width","joint","lower"]],"static log")
            actual=vectors.get((p,g))
            stock=ref["stock"] if ref else ""
            if actual:
                check(int(actual["onepass"])==spent and int(actual["gap"])==gap and
                      (not stock or stock==actual["b6"]), "runtime byte counters")
                stock=actual["b6"]
            examples.append(dict(prompt=p,outputs=g,b6_first=stock,static_width=k,static_reads=old,
                                 head_bytes=head,arena=high,lower_bound=limit,onepass=spent,
                                 gap=gap,saved_vs_static=old-spent,
                                 b6_to_onepass_pct=round(100*(1-spent/int(stock)),6) if stock else "",
                                 source="Linux counters + arithmetic" if actual else "arithmetic"))
    check(prev==(1024,2) and lower+equal+higher==524800 and len(examples)==len(points),
          "complete request triangle")
    check(maxstep==11968, "largest individual decode gap")
    p,g,gap,limit=worst
    report=dict(requests=lower+equal+higher,fewer_than_static=lower,equal_to_static=equal,
                more_than_static=higher,max_step_gap=maxstep,max_total_gap=maxgap,
                max_relative_prompt=p,max_relative_outputs=g,relative_gap_bytes=gap,relative_bound=limit,
                max_relative_pct=round(100*gap/limit,9),ordered_sha256=h.hexdigest())
    return {"examples.csv":as_csv(examples),"coverage.csv":as_csv([report])}


def validate(create=False):
    tables=records()
    for name,content in tables.items():
        target=DATA/name
        if create:
            with target.open("x") as f:
                f.write(content)
        check(target.read_text()==content,name)
    return tables["coverage.csv"]


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true")
    print(validate(parser.parse_args().create),end="")
