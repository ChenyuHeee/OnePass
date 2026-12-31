#!/usr/bin/env python3
"""Calibrate individual K/V stores and compare frozen, equal-size masks in the real host decoder."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import subprocess
import sys

from audit import require, checks
from capture import digest, HERE, ARGS, FLAGS, compile_one, patch, signature
from holdout import NAMES, N
from layerprobe import ALL, program
from layers import records

TRAIN=("register","voyage")
VOCAB=151936
STEPS=8
SIZE=24


def decoder():
    # Reuse tier.h's store, BF16 conversion, loads and reservation quanta unmodified.
    head=(HERE/"tier.h").read_text()
    start=head.index("static void reserve_layers(")
    head=r'''static unsigned masks[2], sparse_mask, group_bytes, starts[A7_LAYERS+1];
static unsigned stride[A7_LAYERS][2];

static void set_layers(void) {
    if (scanf("%x%x", &masks[0], &masks[1])!=2 || (masks[0]|masks[1])>>A7_LAYERS)
        fail("invalid K/V masks");
    for (unsigned l=0; l<A7_LAYERS; ++l) {
        for (unsigned kind=0; kind<2; ++kind)
            stride[l][kind]=A7_KV*(((masks[kind]>>l)&1) ? 2 : 4);
        starts[l+1]=starts[l]+4*(stride[l][0]+stride[l][1]);
    }
    group_bytes=starts[A7_LAYERS];
}

'''+head[start:]
    head=patch(head,"""    unsigned stride=(starts[layer+1]-starts[layer])/8;
    return s->cache+(s->pool_bytes-n)+starts[layer]+(4*value+pos%4)*stride;""",
               """    unsigned offset=starts[layer]+value*4*stride[layer][0]+(pos%4)*stride[layer][value];
    if (offset+stride[layer][value]>starts[layer+1]) fail("row crossed layer");
    return s->cache+(s->pool_bytes-n)+offset;""")
    require(head.count("packed_mask>>layer")==2,"tier.h changed")
    head=head.replace("packed_mask>>layer","masks[value]>>layer")
    code=patch(program(),'#include "bench/kv/tier.h"',head)
    return patch(code,"        if (free_run && (answer==",r'''        FILE *dump=fopen("logits.f32","ab");
        if (!dump || fwrite(vocabulary,sizeof(float),A7_VOCAB,dump)!=A7_VOCAB || fclose(dump))
            fail("cannot write all logits");
        if (free_run && (answer==''')


def units():
    for kind in ("K","V"):
        for l in range(1,SIZE+1):
            bit=1<<(l-1)
            yield f"{kind}{l:02}",(bit if kind=="K" else 0,bit if kind=="V" else 0)


def rank(pilot):
    scores={}
    for label,mask in units():
        points=[]
        for name in TRAIN:
            data=records((pilot/name/(label+"-forced.txt")).read_text(),"distance")
            require(len(data)==STEPS and [int(d["step"]) for d in data]==list(range(1,STEPS+1)),
                    "missing divergence")
            points.extend(float(d["kl"]) for d in data)
        require(all(0<=p<100 for p in points),"KL range")
        scores[label]=mean(points)
    return sorted(scores.items(),key=lambda pair:(pair[1],pair[0]))


def settings(pilot=None):
    yield "control",(0,0)
    if pilot is None:
        yield from units()
        return
    ranking=rank(pilot)
    bits=dict(units())
    selected=[bits[name] for name,_ in ranking[:SIZE]]
    k,v=map(sum,zip(*selected))
    require(k.bit_count()+v.bit_count()==SIZE,"half-size cohort")
    early=(1<<(SIZE//2))-1
    yield "keys",(ALL,0)
    yield "values",(0,ALL)
    yield "early",(early,early)
    yield "late",(ALL^early,ALL^early)
    yield "low",(k,v)
    yield "high",(ALL^k,ALL^v)
    yield "all",(ALL,ALL)


def inputs(folder,name):
    base=(folder/"raw" if name in TRAIN else folder/"holdout"/"raw")/name
    ids=(base/"prompt.txt" if name in TRAIN else folder/"holdout"/"inputs"/(name+".txt")).read_text().split()
    tokens,hashes=signature((base/"native.txt").read_text())
    targets=[t.split()[1] for t in tokens]
    require(len(ids)==N and len(targets)==len(hashes)==STEPS+1,"need 1016 tokens plus eight steps")
    return ids,targets,hashes[1:],checks(base/"state.sha256")[name+".f32"]


def request(masks,free,targets):
    k,v=masks
    return f"{k:06x} {v:06x} dense 256 64 {STEPS} {int(free)} "+" ".join(targets)


def inspect(raw,text):
    import numpy as np
    choices=records(text,"choice")
    hashes=signature(text)[1]
    require(0<len(hashes)==len(choices)<=STEPS and len(raw)==4*VOCAB*len(hashes),"truncated logits")
    array=np.frombuffer(raw,dtype="<f4").reshape(len(hashes),VOCAB)
    require(np.all(np.isfinite(array)),"invalid logits")
    for row,h,c in zip(array,hashes,choices):
        s=np.cumsum(row.view("<u4"),dtype="<u4")
        require(f"{int(s[-1]):08x}{int(s.sum(dtype='<u4')):08x}"==h,"logit checksum mismatch")
        require(int(row.argmax())==int(c["answer"]),"argmax mismatch")
        p=row.astype(np.float64)-row.max()
        nll=float(np.log(np.exp(p).sum())-p[int(c["target"])])
        require(abs(nll-float(c["nll"]))<1e-8,"negative log likelihood")
    return array


def distances(reference,run):
    """Use only teacher-forced prefixes. Evaluate both distributions in float64."""
    import numpy as np
    def log_probs(x):
        y=x.astype(np.float64)-x.max(axis=1,keepdims=True)
        return y-np.log(np.exp(y).sum(axis=1,keepdims=True))
    p,q=map(log_probs,(reference,run))
    kl=(np.exp(p)*(p-q)).sum(axis=1)
    tv=0.5*np.abs(np.exp(p)-np.exp(q)).sum(axis=1)
    for i,(a,b) in enumerate(zip(kl,tv),1):
        require(a>=-1e-12 and 0<=b<=1,"invalid distribution distance")
        yield f"distance step={i} kl={max(float(a),0.0):.12f} tv={float(b):.12f}\n"


def collect(folder,model,states,out,blobs,pilot=None):
    import numpy as np
    require(sys.byteorder=="little","little-endian host required")
    build=checks(folder/"raw"/"build.txt")
    for file in (model,Path(str(model)+".sums")):
        require(digest(file)==build[file.name],"wrong model or sums")
    out.mkdir(exist_ok=False,parents=True)
    blobs.mkdir(exist_ok=True,parents=True)
    trials=list(settings(pilot))
    with TemporaryDirectory() as tmp:
        t=Path(tmp)
        code,exe=t/"split.c",t/"decoder"
        code.write_text(decoder())
        compile_one(code,exe)
        files=[HERE/"split.py",HERE/"tier.h",code,exe,model,Path(str(model)+".sums")]
        (out/"build.txt").write_text(f"NumPy {np.__version__}\n"+" ".join(FLAGS)+"\n"+" ".join(ARGS)+"\n"+
                                      "".join(f"{digest(f)}  {f.name}\n" for f in files))
        for name in (*TRAIN,*(NAMES if pilot else ())):
            dest=out/name
            dest.mkdir()
            ids,targets,native,state=inputs(folder,name)
            st=states/(name+".f32")
            require(digest(st)==state,"wrong state")
            ref=None
            for i,(label,masks) in enumerate(trials):
                if i%8==0:
                    print(name,label,flush=True)
                for free in ([False,True] if pilot else [False]):
                    title=request(masks,free,targets)
                    key=label+("-free" if free else "-forced")
                    path=dest/(key+".txt")
                    with TemporaryDirectory(dir=t) as job:
                        (Path(job)/"prefix.f32").symlink_to(st)
                        proc=subprocess.run([exe,*ARGS,model,*ids],cwd=job,text=True,input=title+"\n",
                                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
                        log="request "+title+"\n"+proc.stdout+f"exit rc={proc.returncode}\n"
                        path.write_text(log)
                        require(proc.returncode==0,f"{name} {key}: {proc.stdout[-300:]}")
                        raw=(Path(job)/"logits.f32").read_bytes()
                    data=inspect(raw,log)
                    if not free:
                        require(len(data)==STEPS,"incomplete forced decode")
                    if label=="control":
                        require(signature(log)[1]==native,"dense control changed")
                        ref=data
                    h=sha256(raw).hexdigest()
                    save=blobs/(h+".f32")
                    if not save.exists():
                        with save.open("xb") as f:
                            f.write(raw)
                    require(digest(save)==h,"different data with same name")
                    with path.open("a") as f:
                        f.write(f"vocabulary count={VOCAB} steps={len(data)} sha256={h}\n")
                        if not free:
                            f.writelines(distances(ref,data))
            print(name,len(trials),"settings checked",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("folder","model","states","out","blobs"):
        p.add_argument(k,type=Path)
    p.add_argument("--pilot",type=Path,help="read completed calibration and run frozen combinations")
    a=p.parse_args()
    collect(a.folder.resolve(),a.model.resolve(),a.states.resolve(),a.out.resolve(),
            a.blobs.resolve(),a.pilot)
