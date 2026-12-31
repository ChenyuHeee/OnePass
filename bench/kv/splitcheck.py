#!/usr/bin/env python3
"""Recompute per-layer scores and joint K/V experiment tables, optionally from full FP32 vectors."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean
import re

from audit import require, checks, MIB
from capture import HERE, digest, signature, ARGS, FLAGS
from holdout import NAMES, N
from layers import records, write, load_tiles, MATRIX, VOCAB
import split

TABLES=("ranking","trials","by-layer","summary")


def allocation(tiles,masks,n):
    """Separate K/V widths. All 24 layers reserve a single contiguous group of four positions."""
    widths=[tuple(256 if mask>>l&1 else 512 for mask in masks) for l in range(24)]
    width=sum(k+v for k,v in widths)
    demand=width*4*((n+3)//4)
    reserved=((demand+98303)//98304)*98304
    cache=[0]*24
    evicted=0
    for l,end,size in tiles:
        if end+reserved>64*MIB:
            evicted+=1
        else:
            cache[l-1]+=size
    hits=sum(cache)
    return widths,cache,dict(kv_used=width*n,kv_pool=reserved,evicted=evicted,cached=hits,
                             hit_bytes=hits,read_bytes=24*MATRIX+VOCAB-hits,mapped_bytes=0)


def version(folder,run):
    native=checks(folder/"raw"/"build.txt")
    build=run/"build.txt"
    files=checks(build)
    require(files["split.c"]==sha256(split.decoder().encode()).hexdigest(),"wrong split program")
    for f in ("tier.h","split.py"):
        require(files[f]==digest(HERE/f),f)
    for f in ("reference.a7q4c","reference.a7q4c.sums"):
        require(files[f]==native[f],f)
    require(all(" ".join(v) in build.read_text().splitlines() for v in (ARGS,FLAGS)) and
            "decoder" in files,"decoder settings")
    return files["decoder"]


def verify_run(path,tiles,targets,native,masks,free,blobs,found,ref=None):
    text=path.read_text()
    require(text.splitlines()[0]=="request "+split.request(masks,free,targets),"wrong split masks")
    require("plan policy=B6 " in text and text.count("\nexit rc=0\n")==1
            and not re.search(r"(?:retries|fallback_rows)=[1-9]",text),"unexpected recovery or exit")
    choices,traffic,steps,dist,meta=(records(text,s) for s in ("choice","traffic","decode","distance","vocabulary"))
    hashes=signature(text)[1]
    count=len(choices)
    require(0<count==len(traffic)==len(steps)==len(hashes)<=split.STEPS and
            len(dist)==(0 if free else split.STEPS) and len(meta)==1,"incomplete split decode")
    require(meta[0]["count"]==str(split.VOCAB) and meta[0]["steps"]==str(count),"logits dimensions")
    h=meta[0]["sha256"]
    require(re.fullmatch("[0-9a-f]{64}",h),"wrong blob ID")
    found.add(h+".f32")
    raw=None
    if blobs is not None:
        b=(blobs/(h+".f32")).read_bytes()
        require(sha256(b).hexdigest()==h,"damaged FP32 blob")
        raw=split.inspect(b,text)
        if not free:
            for saved,line in zip(dist,split.distances(raw if ref is None else ref,raw)):
                measured=records(line,"distance")[0]
                require(all(abs(float(saved[k])-float(measured[k]))<2e-11 for k in ("kl","tv")),
                        "different vocabulary distribution")
    answers=[]
    for i,(c,t,d) in enumerate(zip(choices,traffic,steps),1):
        expected=answers[-1] if free and answers else targets[i-1]
        require(int(c["step"])==i and c["target"]==targets[i] and c["input"]==expected and
                0<=int(c["answer"])<split.VOCAB and 0<=float(c["nll"])<100,"inconsistent history")
        answers.append(c["answer"])
        _,_,values=allocation(tiles,masks,N+i)
        require(all(int(t[k])==v for k,v in values.items()) and
                int(t["pos"])==int(d["pos"])==N+i-1,"incorrect split cache accounting")
        if not free:
            a=dist[i-1]
            kl,tv=map(float,(a["kl"],a["tv"]))
            require(int(a["step"])==i and 0<=tv<=1 and 0<=kl<100 and 2*tv*tv<=kl+1e-10,
                    "inconsistent TV and KL")
    require(count==split.STEPS or (free and answers[-1] in ("151643","151645")),"early stop")
    if masks==(0,0):
        require(hashes==native and answers==targets[1:] and
                all(float(d["kl"])==float(d["tv"])==0 for d in dist),"changed dense reference")
    prefix=next((i for i,(a,b) in enumerate(zip(answers,targets[1:])) if a!=b),count)
    return dict(hashes=hashes,step_kl=[float(d["kl"]) for d in dist],
                step_tv=[float(d["tv"]) for d in dist],prefix=prefix,count=count,
                hits=sum(a==b for a,b in zip(answers,targets[1:])),blob=h,data=raw,
                nll=mean(float(c["nll"]) for c in choices),capacity=values)


def per_layer(tiles,plans):
    for label,masks in plans:
        widths,cache,total=allocation(tiles,masks,1024)
        require(sum(cache)==total["cached"] and 1024*sum(map(sum,widths))==total["kv_used"],"totals")
        for i,((k,v),hit) in enumerate(zip(widths,cache),1):
            yield dict(trial=label,layer=i,K_bytes=k*1024,V_bytes=v*1024,kv_bytes=(k+v)*1024,
                       weight_bytes=MATRIX,cached=hit,streamed=MATRIX-hit)


def totals(results,plans):
    for group,cases in (("calibration",split.TRAIN),("evaluation",NAMES)):
        for name,_ in plans:
            selected=[r for r in results if r["trial"]==name and r["case"] in cases
                      and r["phase"]=="paired"]
            require(len(selected)==len(cases),"missing cohort")
            fields=("k_layers","v_layers","kv_used","kv_pool","cached","read_bytes","evicted")
            fixed={k:selected[0][k] for k in fields}
            require(all(all(x[k]==v for k,v in fixed.items()) for x in selected),"different byte budgets")
            yield dict(group=group,trial=name,cases=len(cases),steps=len(cases)*split.STEPS,
                       forced_match=sum(x["forced_match"] for x in selected),
                       free_prefix_sum=sum(x["free_prefix"] for x in selected),
                       free_complete=sum(x["free_prefix"]==split.STEPS for x in selected),
                       mean_kl=f'{mean(float(x["mean_kl"]) for x in selected):.12f}',
                       mean_tv=f'{mean(float(x["mean_tv"]) for x in selected):.12f}',
                       mean_delta_nll=f'{mean(float(x["delta_nll"]) for x in selected):.12f}',**fixed)


def build(root,out,blobs=None):
    folder=root/"kv-index"
    src=folder/"split"
    tiles=load_tiles(root)
    used=set()
    runs=[]
    sets={"pilot":list(split.settings()),"paired":list(split.settings(src/"pilot"))}
    plans=sets["paired"]
    require(len(set(masks for _,masks in plans))==8 and len(sets["pilot"])==49,"mask coverage")
    for j in range(1,split.STEPS+1):
        require(len({tuple(allocation(tiles,m,N+j)[2].values()) for _,m in plans[1:-1]})==1,
                "not a matched capacity")
    for phase,cases in (("pilot",split.TRAIN),("paired",(*split.TRAIN,*NAMES))):
        base=src/phase
        version(folder,base)
        expected={"build.txt"}
        for name in cases:
            _,targets,native,_=split.inputs(folder,name)
            ref=None
            baseline=None
            for label,masks in sets[phase]:
                readings=[]
                for free in ([False,True] if phase=="paired" else [False]):
                    fn=name+"/"+label+("-free" if free else "-forced")+".txt"
                    expected.add(fn)
                    value=verify_run(base/fn,tiles,targets,native,masks,free,blobs,used,ref)
                    if label=="control" and not free:
                        ref=value["data"]
                        baseline=value["nll"]
                    if label in ("control","all"):
                        oldpath=folder/"layer-runs" if name in split.TRAIN else folder/"holdout"/"raw"
                        old=(oldpath/fn.replace("/all-","/bf16-all-")).read_text()
                        require(value["hashes"]==signature(old)[1],"original whole-layer control")
                    readings.append(value)
                forced=readings[0]
                fprefix=fsteps=fsha=""
                if phase=="paired":
                    greedy=readings[1]
                    fprefix,fsteps,fsha=greedy["prefix"],greedy["count"],greedy["blob"]
                    overlap=min(fprefix+1,fsteps)
                    require(greedy["hashes"][:overlap]==forced["hashes"][:overlap],"free prefix")
                runs.append(dict(phase=phase,case=name,trial=label,
                    k_mask=f"{masks[0]:06x}",v_mask=f"{masks[1]:06x}",
                    k_layers=masks[0].bit_count(),v_layers=masks[1].bit_count(),
                    steps=split.STEPS,forced_match=forced["hits"],free_prefix=fprefix,free_steps=fsteps,
                    mean_kl=f'{mean(forced["step_kl"]):.12f}',mean_tv=f'{mean(forced["step_tv"]):.12f}',
                    delta_nll=f'{forced["nll"]-baseline:.12f}',**forced["capacity"],
                    forced_sha256=forced["blob"],free_sha256=fsha))
        require({str(x.relative_to(base)) for x in base.rglob("*.txt")}==expected,"extra split trials")
    require(len(runs)==146,"setting coverage")
    positions=split.rank(src/"pilot")
    ranking=[dict(rank=i,item=k,layer=int(k[1:]),kind=k[0],selected=int(i<=24),mean_kl=f"{v:.12f}")
             for i,(k,v) in enumerate(positions,1)]
    if blobs is not None:
        require({p.name for p in blobs.glob("*.f32")}==used,"unexpected split vocabulary file")
        print(f"Replayed {len(used)} verified full-vocabulary blobs against 194 decoder logs")
    out.mkdir(parents=True,exist_ok=True)
    for table,data in zip(TABLES,(ranking,runs,list(per_layer(tiles,plans)),list(totals(runs,plans)))):
        write(out/(table+".csv"),data)
    print("Verified 98 per-component and 96 joint replays, including six equal-size K/V choices")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--logits",type=Path)
    a=p.parse_args()
    build(a.root,a.out or (a.root/"kv-index"/"split"),a.logits)
