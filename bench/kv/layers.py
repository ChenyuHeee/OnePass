#!/usr/bin/env python3
"""Layer-level state, sensitivity, dense weight displacement and separate on-board timing."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean,median
import csv
import re

from audit import read_layer, checks, require, native, MIB
from capture import digest, signature, HERE
from decode import treatments
from holdout import NAMES, FIXED, N
from inputs import CASES, DECODE
from layerprobe import variants, program, ALL, MIDDLE

TABLES = ("sensitivity","joint","layer-index","layer-budget","layer-board","holdout")
MATRIX = 8386560
VOCAB = 76575744


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,data):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def records(text,kind):
    return [dict(kv.split("=",1) for kv in line.split()[1:])
            for line in text.splitlines() if line.startswith(kind+" ")]


def tile_cache(tiles,n,packed=0,index=0):
    # tier.h packs compact rows but still rounds total reservation to whole B6 quanta.
    width=24576-512*packed.bit_count()
    used=n*width
    reserved=(((n+3)//4*4*width+98303)//98304)*98304
    available=64*MIB-reserved-index
    cached=[0]*24
    count=0
    for layer,end,size in tiles:
        if end>available:
            break
        count+=1
        cached[layer-1]+=size
    return used,reserved,cached,len(tiles)-count


def load_tiles(root):
    table=rows(root/"tiles.csv")
    totals=defaultdict(int)
    for t in table:
        totals[int(t["layer"])]+=int(t["bytes"])
    require(totals=={0:VOCAB,**{l:MATRIX for l in range(1,25)}},"weight shape")
    ordered=sorted((int(t["shared_at"]),int(t["bytes"]),int(t["layer"]))
                   for t in table if int(t["shared_at"])>=0)
    require(len(ordered)==151 and ordered[0][0]==0 and
            all(a[0]+a[1]==b[0] for a,b in zip(ordered,ordered[1:])),"weight order")
    return [(layer,addr+size,size) for addr,size,layer in ordered]


def capacity(tiles):
    result=[]
    for n in (4,65,72,256,512,1024):
        for label,bf,idx in [("fp32",0,0),("q4-side-index",0,n*1536+24576),
                             ("bf16-middle",MIDDLE,0),("bf16-all",ALL,0)]:
            used,reserved,cached,evicted=tile_cache(tiles,n,bf,idx)
            for i,hit in enumerate(cached):
                kv=n*(512 if (bf>>i)&1 else 1024)
                result.append(dict(positions=n,case=label,layer=i+1,weight_bytes=MATRIX,
                                   cached=hit,streamed=MATRIX-hit,kv_bytes=kv,index_bytes=idx//24,
                                   total_kv_used=used,total_kv_reserved=reserved,total_evicted=evicted,
                                   total_streamed=MATRIX*24+VOCAB-sum(cached)))
            require(sum(r["kv_bytes"] for r in result[-24:])==used and
                    sum(cached)+reserved+idx<=64*MIB,"budget overflow")
    return result


def check_run(text,tiles,prefix,targets,reference,bf,sp,free,r,k):
    steps=len(reference)
    title=f"request {bf:06x} {sp:06x} shared {r} {k} {steps} {int(free)} "+" ".join(map(str,targets))
    require(text.splitlines()[0]==title and "plan policy=B6 " in text, "layer masks")
    require(not re.search(r"(?:retries|fallback_rows)=[1-9]",text), "unplanned host recovery")
    choices,traffic=records(text,"choice"),records(text,"traffic")
    require(0<len(choices)==len(traffic)==len(records(text,"decode"))<=steps,"step count")
    answers,nll,hashes,read=[],[],[],[]
    for j,(c,t) in enumerate(zip(choices,traffic),1):
        require(int(c["step"])==j and int(c["target"])==targets[j] and
                int(c["input"])==(answers[-1] if free and answers else targets[j-1]),"teacher order")
        used,reserved,cache,evicted=tile_cache(tiles,prefix+j,bf)
        expected=dict(pos=prefix+j-1,kv_pool=reserved,kv_used=used,cached=sum(cache),
                      hit_bytes=sum(cache),mapped_bytes=0,evicted=evicted,
                      read_bytes=MATRIX*24+VOCAB-sum(cache))
        require(all(int(t[key])==v for key,v in expected.items()),"KV/weight accounting")
        require(0<=int(c["answer"])<151936 and 0<=float(c["nll"])<1e6,"invalid result")
        answers.append(int(c["answer"]))
        nll.append(float(c["nll"]))
        hashes.append(t["logits"])
        read.append(int(t["read_bytes"]))
    require(len(answers)==steps or (free and answers[-1] in (151643,151645)), "short inference")
    if not (bf|sp):
        require(reference==hashes and answers==targets[1:],"full precision control")
    return dict(answers=answers,nll=mean(nll),hashes=hashes,read=read,used=used,reserved=reserved,
                cache=sum(cache),evicted=evicted)


def analyze_case(folder,name,tiles,prefix,targets,reference,settings,r,k):
    data={}
    for label,bf,sp,free in settings:
        file=folder/name/(label+("-free" if free else "-forced")+".txt")
        run=check_run(file.read_text(),tiles,prefix,targets,reference,bf,sp,free,r,k)
        data[label,free]=run
    require(len(data)==len(list((folder/name).glob("*-*.txt"))),"unlisted sensitivity run")
    base=data["control",False]
    for label,bf,sp,free in settings:
        if free:
            continue
        forced=data[label,False]
        natural=data.get((label,True))
        if natural:
            answers=natural["answers"]
            prefix_len=next((i for i,(a,t) in enumerate(zip(answers,targets[1:])) if a!=t),len(answers))
            require(natural["hashes"][:prefix_len+1]==forced["hashes"][:prefix_len+1],
                    "different logits on the same prefix")
        diff=[a-b for a,b in zip(base["read"],forced["read"])]
        yield dict(case=name,trial=label,positions=prefix+len(reference),steps=len(reference),
                   bf16_layers=bf.bit_count(),block_layers=sp.bit_count(),
                   forced_match=sum(a==b for a,b in zip(forced["answers"],targets[1:])),
                   free_prefix=prefix_len if natural else "",
                   free_steps=len(answers) if natural else "",
                   same_logits=sum(a==b for a,b in zip(forced["hashes"],reference)),
                   nll=f'{forced["nll"]:.9f}',delta_nll=f'{forced["nll"]-base["nll"]:.9f}',
                   kv_used=forced["used"],kv_pool=forced["reserved"],evicted=forced["evicted"],
                   cached=forced["cache"],last_read=forced["read"][-1],last_saved=diff[-1],
                   decode_saved=sum(diff))


def main_cases(folder,tiles):
    report=[]
    path=folder/"layer-runs"
    files=checks(path/"inputs.sha256")
    for script in ("tier.h","layerprobe.py"):
        require(files[script]==digest(HERE/script),script)
    require(sha256(program().encode()).hexdigest()==files["tier.c"],"tiered kernel")
    for name in CASES:
        targets,full=native(folder,name)
        r,k=treatments(name)[0][1:]
        report.extend(analyze_case(path,name,tiles,CASES[name],targets,full,list(variants(name)),r,k))
    return report


def holdout(folder,tiles):
    path=folder/"holdout"/"raw"
    files=checks(path/"inputs.sha256")
    for script in ("tier.h","holdout.py"):
        require(files[script]==digest(HERE/script),script)
    require(files["tier.c"]==sha256(program().encode()).hexdigest(),"tiered source")
    for filename in ("trace.c","reference.a7q4c","reference.a7q4c.sums"):
        require(files[filename]==checks(folder/"raw"/"build.txt")[filename],"different inputs")
    settings=[(label,mask,0,free) for label,mask in FIXED.items() for free in (False,True)]
    result=[]
    seen={(folder/"raw"/name/"prompt.txt").read_bytes() for name in CASES}
    for name in NAMES:
        ids=(folder/"holdout"/"inputs"/(name+".txt")).read_bytes()
        require(ids not in seen and len(ids.split())==N,"duplicate or short confirmation")
        seen.add(ids)
        log=(path/name/"native.txt").read_text()
        lines,full=signature(log)
        require(2<=len(lines)==len(full)<=DECODE+1 and
                signature((path/name/"capture.txt").read_text())==(lines,full),"confirmation trace")
        require(list(checks(path/name/"state.sha256"))==[name+".f32"],"confirmation archive")
        targets=[int(line.split()[1]) for line in lines]
        require(len(targets)==DECODE+1 or targets[-1] in (151643,151645),"premature stop")
        result.extend(analyze_case(path,name,tiles,N,targets,full[1:],settings,256,64))
    return result


def join_layers(folder,report):
    table={(row["case"],row["trial"]):row for row in report}
    result=[]
    for name in CASES:
        r,k=treatments(name)[0][1:]
        groups=defaultdict(list)
        for method in ("rows","shared"):
            for row in rows(folder/"masks"/f"{name}-{method}-{r}-{k}.csv"):
                groups[method,int(row["layer"])+1].append(row)
        for layer in range(1,25):
            bf=table[name,f"bf16-L{layer:02d}"]
            sp=table.get((name,f"blocks-L{layer:02d}"),{})
            row=dict(case=name,layer=layer,r=r,k=k,bf16_match=bf["forced_match"],
                     bf16_delta_nll=bf["delta_nll"],blocks_match=sp.get("forced_match",""),
                     blocks_delta_nll=sp.get("delta_nll",""))
            for method in ("rows","shared"):
                data=groups[method,layer]
                rates=[read_layer(x,method,r,k) for x in data]
                values=dict(k_blocks=mean(x[0] for x in rates),v_blocks=mean(x[1] for x in rates),
                            mass=mean(float(y) for x in data for y in x["mass"].split()),
                            recall=mean(int(x["recall_hits"])/(14*k) for x in data))
                row.update({method+"_"+key:f"{val:.8f}" for key,val in values.items()})
            result.append(row)
    return result


def on_board(root,tiles,earlier=False):
    phases=rows(root/"phases.csv")+rows(root/"sustained"/"phases.csv")
    layers=rows(root/"layers.csv")+rows(root/"sustained"/"layers.csv")
    if earlier:
        from detail import examine,tiles_from
        phases=[p for p in phases if not p["tag"].startswith("deep")]
        layers=[l for l in layers if not l["tag"].startswith("deep")]
        for round_id in ("h1","h2"):
            for tag in ("deep4","deep6"):
                trace=root/"board"/f"deep-{round_id}-{tag}.txt"
                p,_,l=examine(trace,tiles_from(root/"tiles.csv"),root/"host")
                phases.extend(p)
                layers.extend(l)
    chosen={(p["file"],int(p["pos"])):p for p in phases if p["phase"]=="decode"}
    events=defaultdict(list)
    for item in layers:
        key=(item["file"],int(item["pos"]))
        if key not in chosen:
            continue
        p=chosen[key]
        events[item["tag"],key[1]+1,int(item["layer"])].append(
            (float(item["elapsed_s"]),int(item["nonresident_bytes"]),int(p["kv_reserved_bytes"])))
    result=[]
    for (tag,n,layer),trials in sorted(events.items()):
        times,streamed,reserved=zip(*trials)
        require(len(set(streamed))==len(set(reserved))==1,"different physical plans")
        if tag in ("B6","seq6first","deep6","wide6"):
            _,_,cache,_=tile_cache(tiles,n)
            require(cache[layer-1]==MATRIX-streamed[0],"B6 control mismatch")
        result.append(dict(tag=tag,n=n,layer=layer,repeats=len(trials),
                           weight_bytes=MATRIX,cached=MATRIX-streamed[0],streamed=streamed[0],
                           kv_used=n*1024,kv_reserved=reserved[0]//24,kv_head_visits=n*1024*7,
                           median_s=f"{median(times):.6f}",min_s=min(times),max_s=max(times)))
    for tag in ("deep4","deep6"):
        require(len([r for r in result if r["tag"]==tag and r["repeats"]==(2 if earlier else 3)])==24,
                "incomplete long pairs")
    return result


def build(root,out,preview=False):
    folder=root/"kv-index"
    tiles=load_tiles(root)
    joint=main_cases(folder,tiles)
    out.mkdir(parents=True,exist_ok=True)
    write(out/"joint.csv",[r for r in joint if "-L" not in r["trial"]])
    write(out/"sensitivity.csv",[r for r in joint if "-L" in r["trial"]])
    write(out/"layer-index.csv",join_layers(folder,joint))
    write(out/"layer-budget.csv",capacity(tiles))
    print(f"Derived {len(joint)} sensitivity and combined policies across 24 layers")
    if (folder/"holdout"/"raw").is_dir() or not preview:
        result=holdout(folder,tiles)
        write(out/"holdout.csv",result)
        print(f"Checked {len(result)} frozen confirmation cases")
    if not preview:
        write(out/"layer-board.csv",on_board(root,tiles))
        print("Verified per-layer A7 weight, KV and time records")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--preview",action="store_true",help="only replay available host trials")
    a=p.parse_args()
    build(a.root,a.out or a.root/"kv-index",a.preview)
