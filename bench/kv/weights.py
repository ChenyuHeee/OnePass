#!/usr/bin/env python3
"""Replay the original eviction sequence and audit a second same-byte layer assignment."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean,pstdev

from audit import HERE, require, checks, digest, signature
from inputs import CASES
from layerprobe import program
from holdout import FIXED
from redistribute import layout
from layers import MATRIX, VOCAB, rows, records, write, tile_cache, load_tiles

TABLES=("placement","distribution","by-layer")


def assign(table):
    """Independent first-fit over same-size tiles ordered by layer occupancy."""
    slots=sorted([x for x in table if x["shared_at"]>=0],key=lambda x:x["shared_at"])
    pending=defaultdict(list)
    for x in table:
        if x["layer"]:
            pending[x["bytes"],x["layer"]].append(x["tile"])
    used=[0]*25
    counts=[0]*25
    out=[]
    for j,t in enumerate(slots):
        size=t["bytes"]
        layer=min((l for l in range(1,25) if pending[size,l]),key=lambda l:(used[l],counts[l],l))
        index=pending[size,layer].pop(0)
        used[layer]+=size
        counts[layer]+=1
        out.append(dict(slot=j,tile=index,size=size,end=t["shared_at"]+size,layer=layer,
                        original=t["tile"],original_layer=t["layer"]))
    require(len({p["tile"] for p in out})==151 and sum(used)==66731328,"placement")
    return out


def verify_raw(root,raw,assignments):
    files=checks(raw/"inputs.sha256")
    for f in ("redistribute.py","balance.h"):
        require(files[f]==digest(HERE/f),f)
    for f,content in [("byte-layout.c",layout()),("tier.c",program())]:
        require(files[f]==sha256(content.encode()).hexdigest(),f)
    host=checks(root/"host"/"inputs.sha256")
    for f in ("reference.a7q4c","reference.a7q4c.sums"):
        require(host[f]==files[f],"model checksum")
    events=[{k:str(v) for k,v in row.items() if not k.startswith("original")} for row in assignments]
    for name in CASES:
        names=[label+"-forced.txt" for label in FIXED]
        if name!="voyage":
            names.append("full.txt")
        require(sorted(f.name for f in (raw/name).glob("*.txt"))==sorted(names),"missing comparison")
        for file in names:
            if file=="full.txt":
                ref=root/"kv-index"/"raw"/name/"native.txt"
            else:
                ref=root/"kv-index"/"layer-runs"/name/file
            control=ref.read_text()
            candidate=(raw/name/file).read_text()
            require(records(candidate,"placement")==events,"C/Python placement mismatch")
            require(signature(candidate)==signature(control) and records(candidate,"choice")==records(control,"choice"),
                    "different predictions or logit checksums")
            require(len(records(candidate,"traffic"))==len(records(control,"traffic"))>0,"traffic steps")
            keys="pos read_bytes mapped_bytes hit_bytes cached kv_used kv_pool evicted".split()
            for a,b in zip(records(candidate,"traffic"),records(control,"traffic")):
                require(all(a[key]==b[key] for key in keys),"different byte schedule")


def spread(table,slots,key):
    resident={s[key] for s in slots}
    misses=[x for x in table if x["tile"] not in resident]
    segments=1+sum(x["offset"]+x["bytes"]!=y["offset"] for x,y in zip(misses,misses[1:]))
    need=[0]*24
    for item in misses:
        if item["layer"]:
            need[item["layer"]-1]+=item["bytes"]
    require(sum(need)+VOCAB==sum(t["bytes"] for t in misses),"classifier accounting")
    return need,segments


def build(root,out):
    folder=root/"kv-index"/"weights"
    tiles=load_tiles(root)
    table=[{k:int(v) for k,v in row.items() if k!="field"} for row in rows(root/"tiles.csv")]
    slots=assign(table)
    verify_raw(root,folder/"raw",slots)
    data,details=[],[]
    # Every B6 four-position boundary plus 65, and the measured mixed-precision cases.
    for n in sorted([65]+list(range(4,1025,4))):
        for label,mask in FIXED.items():
            keep=n in {4,65,72,256,512,1024}
            if not keep and mask:
                continue
            used,reserved,baseline,evicted=tile_cache(tiles,n,mask)
            active=slots[:len(slots)-evicted]
            a,sa=spread(table,active,"original")
            b,sb=spread(table,active,"tile")
            require(sum(a)==sum(b) and [MATRIX-v for v in a]==baseline,"unequal streaming volume")
            row=dict(positions=n,storage=label,kv_used=used,kv_reserved=reserved,evicted=evicted,
                     cached=sum(baseline),streamed=sum(a)+VOCAB)
            for tag,values,segments in (("stripe",a,sa),("bytes",b,sb)):
                row.update({tag+"_max":max(values),tag+"_min":min(values),
                            tag+"_range":max(values)-min(values),
                            tag+"_cv_pct":round(pstdev(values)*100/mean(values),6),
                            tag+"_segments":segments})
            data.append(row)
            if keep:
                for i,(x,y) in enumerate(zip(a,b)):
                    details.append(dict(positions=n,storage=label,layer=i+1,kv_bytes=n*(512 if mask>>i&1 else 1024),
                                        weight_bytes=MATRIX,stripe_cached=MATRIX-x,bytes_cached=MATRIX-y,
                                        stripe_streamed=x,bytes_streamed=y,delta=y-x))
    out.mkdir(parents=True,exist_ok=True)
    for name,body in zip(TABLES,(slots,data,details)):
        write(out/(name+".csv"),body)
    print("Verified 151 equal-sized cache slot pairs, 3 full prompts and 12 host decode comparisons")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    build(a.root,a.out or a.root/"kv-index"/"weights")
