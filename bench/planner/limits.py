#!/usr/bin/env python3
"""Bound all legal requests. Old FP32 KV stays in the pool. Newly computed KV can wait in Batch."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import re

from check_output import signature
from deferred import identities, INPUTS, FLAGS, args_for
from solve import (ROOT, BODY, COUNT, VOCAB, POOL, LIMIT, BATCH, read, require, batches,
                   geometry, request, bound, write, optimum, STEP)

MATRIX=COUNT*BODY
SHAPES=LIMIT*(LIMIT+1)//2
FILES=("deferred.csv","worst.csv")


def breakdown(p,g,shared):
    original=request(p,g,shared)
    first,last=original["first_batch"],original["last_position"]
    b6,page=original["b6_first"],original["optimal"]
    # Postponing the page release shifts the same sum by one endpoint.
    after=page-(bound(first)[0]-bound(last)[0])
    tight=optimum(p,g)
    require(b6>=page>=after>=tight,"invalid bounds")
    pos=0
    reads=0
    for n,logits in batches(p,g):
        reads+=MATRIX+VOCAB*logits-(POOL-STEP*pos if pos else 0)
        pos=n
    require(reads==tight,"closed form")
    return dict(prompt=p,output=g,passes=original["passes"],first_batch=first,last_position=last,
                b6_first=b6,page_before=page,page_after=after,token_after=tight,
                align_saved=b6-page,delay_saved=page-after,rounding_saved=after-tight,
                total_saved=b6-tight,saved_pct=round(100*(b6-tight)/b6,8),
                end_kv=last*STEP,end_weights=POOL-last*STEP)


def sweep(root):
    """Independent DP and integer ratio comparison. No timings, hardware or model inputs."""
    table=read(root/"planner"/"capacity.csv")
    require(len(table)==LIMIT//4,"capacity table")
    resident=[0]+[int(table[(n-1)//4]["b6_cached"]) for n in range(1,LIMIT+1)]
    pages=[0]+[bound(n)[0] for n in range(1,LIMIT+1)]
    prior=[0]+[POOL-STEP*n for n in range(1,LIMIT+1)]
    raw,early,late,exact=([0] for _ in range(4))
    kinds=["page_before","page_after","token_after"]
    winners=[None]*6
    count=0
    for p in range(1,LIMIT+1):
        j=(p-1)//BATCH*BATCH
        raw.append(MATRIX+raw[j]-(resident[p] if j else 0))
        predecessors=range(max(0,p-BATCH),p)
        early.append(MATRIX+min(early[k]-(pages[p] if k else 0) for k in predecessors))
        late.append(MATRIX+min(late[k]-pages[k] for k in predecessors))
        exact.append(MATRIX+min(exact[k]-prior[k] for k in predecessors))
        a,b,c,d=raw[p],early[p],late[p],exact[p]
        for last in range(p,LIMIT+1):
            g=last-p+1
            extra=VOCAB if g==1 else VOCAB+MATRIX
            a+=extra-(resident[last] if g>1 else 0)
            b+=extra-(pages[last] if g>1 else 0)
            c+=extra-(pages[last-1] if g>1 else 0)
            d+=extra-(prior[last-1] if g>1 else 0)
            require(a>=b>=c>=d==optimum(p,g),"DP differs from closed form")
            require((a==d)==(g==1 and p<=BATCH),"tie rule")
            count+=1
            for idx,cost in enumerate((b,c,d)):
                diff=a-cost
                old=winners[idx]
                if old is None or diff*old[1]>a*old[0]:
                    winners[idx]=(diff,a,p,g)
                old=winners[idx+3]
                if old is None or diff>old[0]:
                    winners[idx+3]=(diff,a,p,g)
    require(count==SHAPES,"coverage")
    rows=[]
    shared,_=geometry(root)
    for i,(diff,a,p,g) in enumerate(winners):
        k=kinds[i%3]
        r=breakdown(p,g,shared)
        require(r["b6_first"]==a and r[k]==a-diff,"winning shape does not replay")
        rows.append(dict(goal="fraction" if i<3 else "bytes",policy=k,shapes=count,
                         prompt=p,output=g,b6_first=a,minimum=a-diff,saved=diff,
                         saved_pct=round(100*diff/a,8)))
    return rows


def verify_logs(root,folder):
    lines=(folder/"build.txt").read_text().splitlines()
    require(lines[0]==" ".join(FLAGS),"compiler flags")
    expected=identities(root)
    observed={s[66:]:s[:64] for s in lines[1:]}
    require(len(lines)==len(observed)+1 and set(observed)==set(expected)|{"check-deferred","a7-qwen-deferred"}
            and all(observed[k]==v for k,v in expected.items()),"source or model identity")
    require((folder/"addresses.txt").read_text().strip()==
            "Verified 1024 reservations, 49152 KV rows, matrix row identities and split reads","address test")
    for name,(ids,g,_,ref) in INPUTS.items():
        p=len(ids)
        raw=(folder/(name+".txt")).read_text()
        require(raw.splitlines()[0]=="args "+" ".join(args_for(name)),"input")
        result=signature(raw)
        require(len(result[0])==len(result[1])==g and result==signature((root/ref).read_text()),
                "top five or vocabulary checksum "+name)
        require("plan policy=deferred-kv fill=first" in raw and "preload_bytes=0 " in raw and
                "done generated="+str(g)+" " in raw and "prefetch=double-buffer dot=fixed format=compact36" in raw
                and not re.search(r"(?:retries|fallback_rows|reread_mib)=[1-9]",raw),"run status "+name)
        def records(kind):
            return [dict(w.split("=",1) for w in row.split()[1:])
                    for row in raw.splitlines() if row.split()[0] in kind]
        phases=records({"prefill","decode"})
        counters=records({"traffic"})
        schedule=list(batches(p,g))
        require(len(counters)==len(phases)==len(schedule),"missing pass")
        total=prev=0
        for (n,logits),r,phase in zip(schedule,counters,phases):
            hit=POOL-STEP*prev if prev else 0
            cost=MATRIX+VOCAB*logits-hit
            want=dict(pos=prev,read_bytes=cost,hit_bytes=hit,cached=POOL-STEP*n,kv_used=STEP*n,
                      kv_pool=STEP*n,evicted_kib=COUNT*(n-schedule[0][0]),mapped_bytes=0)
            require(all(int(r[k])==v for k,v in want.items()) and ("logits" in r)==logits and
                    int(phase["pos"])==prev and int(phase["input"])==n-prev,"deferred KV traffic")
            total+=int(r["read_bytes"])
            prev=n
        require(total==optimum(p,g),"deferred total")
        print(f"{p} inputs, {g} outputs, {total:,} bytes. Greedy tokens, top five and logit checksums matched.")


def generate(root,out):
    shared,_=geometry(root)
    pairs=[(int(r["prompt"]),int(r["output"])) for r in read(root/"planner"/"requests.csv")]
    summaries=sweep(root)
    pairs+=[(441,1),(1023,2)]
    out.mkdir(exist_ok=True,parents=True)
    write(out/FILES[0],[breakdown(p,g,shared) for p,g in pairs])
    write(out/FILES[1],summaries)
    print(f"Verified {SHAPES:,} requests. Max reduction over B6-first: {summaries[2]['saved_pct']:.6f}%")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--logs",type=Path)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--out",type=Path)
    group.add_argument("--verify",action="store_true")
    a=parser.parse_args()
    dest=a.root/"planner"
    if a.logs or a.verify:
        verify_logs(a.root,a.logs or dest/"deferred")
    if a.out:
        generate(a.root,a.out)
    elif a.verify:
        with TemporaryDirectory() as workspace:
            temp=Path(workspace)
            generate(a.root,temp)
            for name in FILES:
                require((dest/name).read_bytes()==(temp/name).read_bytes(),name)
    elif not a.logs:
        parser.error("select --verify, --logs or --out")
