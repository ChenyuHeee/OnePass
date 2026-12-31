#!/usr/bin/env python3
"""Find the best static activation workspace and weight/KV pool for an entire request."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_sources import matches as matches_build_input

import joint
from check_output import signature,file_hash
from solve import (ROOT,POOL,PAGE,LIMIT,COUNT,BODY,VOCAB,STEP,HERE,require,read,write,
                   geometry,request,optimum)

FIXED=8<<20
BUDGET=80<<20
SCRATCH=4*(896+2*128+1+64+4864)+76*140
M=COUNT*BODY
FILES=("joint.csv","intervals.csv","policy.sha256")


def capacity(k):
    require(1<=k<=LIMIT,"width")
    return min(POOL,(BUDGET-FIXED-k*SCRATCH)//PAGE*PAGE)


def candidates(p):
    """Keep only nondominated widths. Earlier widths have at least as large a pool."""
    require(1<=p<=LIMIT,"prompt")
    best=None
    # Below this width the pool is constant. A wider batch can reproduce
    # every narrower partition, strictly improving at least one boundary.
    unchanged=(BUDGET-FIXED-POOL)//SCRATCH
    for k in range(min(p,unchanged),p+1):
        extra=(p-1)//k
        cache=capacity(k)
        # Sum of the noninitial prefill starts p-k, p-2k, ..., p-extra*k.
        base=M+VOCAB+extra*(M-cache)+STEP*(extra*p-k*extra*(extra+1)//2)
        if best is None or base<best:
            yield base,k,cache
            best=base


def choose(p,g,options=None):
    require(p>0 and g>0 and p+g-1<=LIMIT,"invalid request length")
    d=g-1
    # The remainder of the decode cost is identical for every candidate.
    cost,k,pool=min((base-d*pool,k,pool) for base,k,pool in
                    (options if options is not None else candidates(p)))
    return cost+d*(M+VOCAB+STEP*p)+STEP*d*(d-1)//2,k,pool


def solution(p,g,shared):
    planned,k,pool=choose(p,g)
    b=(p+k-1)//k
    first=p-(b-1)*k
    positions=list(range(first,p+1,k))+list(range(p+1,p+g))
    direct=M*len(positions)+VOCAB*g-sum(pool-STEP*n for n in positions[:-1])
    require(planned==direct,"joint read schedule")
    b6=request(p,g,shared)["b6_first"]
    final=p+g-1
    # A relaxed lower bound grants a full 64 MiB even when scratch needs extra bytes.
    lower=M+VOCAB+sum(M+VOCAB-POOL+STEP*n for n in range(p,final))
    require(lower<=planned<=optimum(p,g)<=b6,"logical lower bound")
    return dict(prompt=p,output=g,width=k,first=first,prefill=b,scratch=k*SCRATCH,pool=pool,
                budget_with_margin=FIXED+k*SCRATCH+pool,kv_end=STEP*final,
                weights_end=pool-STEP*final,stock=b6,optimized8=optimum(p,g),joint=planned,
                lower=lower,remaining=planned-lower,saved=b6-planned,
                saved_pct=round(100*(b6-planned)/b6,8))


def sweep():
    """Compare with a C enumeration of every width for every pair via an ordered digest."""
    digest=sha256()
    data=[]
    total=0
    for p in range(1,LIMIT+1):
        opts=list(candidates(p))
        old=None
        for g in range(1,LIMIT+2-p):
            reads,k,pool=choose(p,g,opts)
            digest.update(f"{p} {g} {k} {pool} {reads}\n".encode())
            if old!=k:
                data.append(dict(prompt=p,min_output=g,max_output=g,width=k,
                                 prefill=(p+k-1)//k,first=(p-1)%k+1,
                                 scratch=k*SCRATCH,pool=pool))
                require(old is None or old>k,"longer generation should not reduce the pool")
                old=k
            else:
                data[-1]["max_output"]=g
            require(reads<=optimum(p,g) and FIXED+k*SCRATCH+pool<=BUDGET,"blocked choice")
            total+=1
    require(total==524800,"request coverage")
    return data,digest.hexdigest()


def generate(root,out):
    shared,_=geometry(root)
    pairs=[(int(r["prompt"]),int(r["output"])) for r in read(root/"planner"/"deferred.csv")]
    pairs.extend(((239,2),(240,2),(256,2),(512,2),(512,16),(512,17),(512,240),(768,2),(768,128),(896,128)))
    cases=[solution(p,g,shared) for p,g in pairs]
    intervals,digest=sweep()
    out.mkdir(parents=True,exist_ok=True)
    write(out/FILES[0],cases)
    write(out/FILES[1],intervals)
    with (out/FILES[2]).open("x") as f:
        f.write(digest+"  -\n")
    print(f"{len(intervals)} width intervals for 524,800 input/output pairs, exact C policy digest {digest}")
    return digest


def records(raw,kind):
    return [dict(token.split("=",1) for token in line.split()[1:])
            for line in raw.splitlines() if line.startswith(kind+" ")]


def one(raw,kind):
    items=records(raw,kind)
    require(len(items)==1,kind)
    return items[0]


def verify_case(root,folder,key,ref,shared,rv32=False):
    pids,g,_,_=joint.vectors(root)[key]
    p=len(pids)
    name="rv32" if rv32 else key
    raw=(folder/(name+".txt")).read_text()
    require(raw.splitlines()[0]=="args "+" ".join(joint.arguments(root,key)),"joint input "+name)
    sig=signature(raw)
    require(sig==signature(ref.read_text()) and len(sig[0])==len(sig[1])==g,"joint outputs "+name)
    require(one(raw,"done")["generated"]==str(g) and not re.search(r"(?:retries|fallback_rows)=[1-9]",raw),
            "joint outcome "+name)
    if rv32:
        require(raw.strip().endswith("exit rc=0"),"emulator exit")
    r=solution(p,g,shared)
    k,pool=r["width"],r["pool"]
    require(one(raw,"joint")==dict(batch=str(k),pool=str(pool),scratch=str(r["scratch"]),planned=str(r["joint"])),
            "joint plan")
    plan,ready=one(raw,"plan"),one(raw,"ready")
    require(plan["policy"]=="joint" and plan["fill"]=="first" and plan["preload_bytes"]=="0" and
            int(plan["pool_bytes"])==pool and int(ready["batch"])==k and ready["budget_mib"]=="80"
            and ready["format"]=="compact36" and ready["dot"]=="fixed" and ready["prefetch"]=="double-buffer",
            "wrong joint mode")
    fixed=(int(ready["context"])+p)*4+3*(512<<10)+int(plan["table_bytes"])+int(plan["runner"])+(2<<20)
    fixed+=int(plan["tile_index"])+4*int(ready["tile_count"])
    require(fixed<=FIXED and int(plan["estimate"])==fixed+pool+r["scratch"],"allocation estimate")
    counts=records(raw,"traffic")
    batches=records(raw,"prefill")+records(raw,"decode")
    expected=list(range(r["first"],p+1,k))+list(range(p+1,p+g))
    require(len(counts)==len(batches)==len(expected) and len(records(raw,"prefill"))==r["prefill"],
            "wrong joint schedule")
    prev=total=0
    for n,phase,row in zip(expected,batches,counts):
        hit=pool-STEP*prev if prev else 0
        cost=M+VOCAB*(n>=p)-hit
        goal=dict(pos=prev,read_bytes=cost,hit_bytes=hit,kv_pool=STEP*n,kv_used=STEP*n,cached=pool-STEP*n,
                  evicted_kib=COUNT*(n-r["first"]),mapped_bytes=0)
        require(all(int(row[k])==v for k,v in goal.items()) and
                int(phase["pos"])==prev and int(phase["input"])==n-prev and
                ("logits" in row)==(n>=p),"joint counters "+name)
        total+=int(row["read_bytes"])
        prev=n
    require(total==r["joint"],"joint total "+name)
    print(f"{name} matched {g} outputs and all {len(counts)} forward passes, {total:,} bytes")


def verify_logs(root,folder,cross,digest):
    def hashes(file):
        return {name:sha for sha,name in re.findall(r"^([0-9a-f]{64})  (.+)$",file.read_text(),re.M)}
    arch=hashes(folder/"build.txt")
    want=joint.identities(root)
    require((folder/"build.txt").read_text().splitlines()[0]==" ".join(joint.FLAGS) and
            set(arch)==set(want)|set(joint.NAMES) and all(arch[k]==v for k,v in want.items()),
            "host provenance")
    shared,_=geometry(root)
    control=folder/"control-deep.txt"
    raw=control.read_text()
    require(raw.splitlines()[0]=="args "+" ".join(joint.arguments(root,"deep",True)) and
            one(raw,"plan")["policy"]=="B6" and one(raw,"plan")["fill"]=="first"
            and len(records(raw,"prefill"))==8 and one(raw,"done")["generated"]=="2"
            and sum(int(x["read_bytes"]) for x in records(raw,"traffic"))==request(64,2,shared)["b6_first"],
            "Mac deep control")
    for name,(_,_,_,reference) in joint.vectors(root).items():
        verify_case(root,folder,name,control if name=="deep" else root/reference,shared)
    if cross:
        seen=hashes(cross/"build.txt")
        need={name:want["generated/"+name] for name in joint.sources()}
        require(matches_build_input(HERE/"cross.sh", seen["/in/cross.sh"]), "planner launcher")
        need["/in/cross.sh"] = seen["/in/cross.sh"]
        need["/in/policies.c"] = file_hash(HERE/"policies.c")
        need.update({"/in/"+k:want[k] for k in ("model.a7q4c","model.a7q4c.sums")})
        need["/in/prompt.txt"]=file_hash(root/"kv-index/raw/story/prompt.txt")
        need["-"]=digest
        require(set(seen)==set(need)|{"/out/bin/a7-qwen-joint"} and
                all(seen[k]==v for k,v in need.items()),"cross build or policy enumeration mismatch")
        verify_case(root,cross,"deep",root/"deep-reference/ref-h1-deep6.txt",shared,rv32=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--prompt",type=int,default=64)
    p.add_argument("--new",type=int,default=2)
    p.add_argument("--logs",type=Path)
    p.add_argument("--cross",type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true")
    group.add_argument("--out",type=Path)
    a=p.parse_args()
    target=a.root/"planner"
    if a.verify:
        with TemporaryDirectory() as td:
            tmp=Path(td)
            fingerprint=generate(a.root,tmp)
            for name in FILES:
                require((target/name).read_bytes()==(tmp/name).read_bytes(),name)
            verify_logs(a.root,target/"joint",target/"joint-rv32",fingerprint)
        print("Matched native and RV32 output controls, all traffic and 524,800 C decisions.")
    elif a.out:
        digest=generate(a.root,a.out)
        if a.logs:
            verify_logs(a.root,a.logs,a.cross,digest)
    else:
        if a.logs or a.cross:
            p.error("use --out with --logs and --cross")
        if a.prompt<1 or a.new<1 or a.prompt+a.new-1>LIMIT:
            p.error("positive prompt and output lengths with prompt + new - 1 <= 1024 required")
        result=solution(a.prompt,a.new,geometry(a.root)[0])
        for key,value in result.items():
            print(f"{key:20} {value:>16,}")
