#!/usr/bin/env python3
"""Separate per-layer KV storage / selection sensitivity in isolated host decodes."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import tempfile

from capture import ARGS, HERE, compile_one, digest, patch, signature
from decode import source, treatments
from inputs import CASES, DECODE

ALL = (1<<24)-1
MIDDLE = sum(1<<(i-1) for i in (8,9,10))


def variants(name):
    # Exploratory. The middle three were picked after looking at dense attention mass.
    for l in range(24):
        yield f"bf16-L{l+1:02}",1<<l,0,False
        if CASES[name]>1000:
            yield f"blocks-L{l+1:02}",0,1<<l,False
    for label,bf,sp in [("control",0,0),("bf16-all",ALL,0),("bf16-middle",MIDDLE,0),
                        ("blocks-middle",0,MIDDLE),("bf16-outside",ALL^MIDDLE,0)]:
        for free in [False,True]:
            yield label,bf,sp,free


def program():
    src = source()
    start = src.index("static inline float *kv_row(")
    end = src.index('#include "bench/kv/shadow.h"')
    header = (HERE/"shadow.h").read_text()
    header = patch(header, "    a7_stream_reserve_kv(&r->stream, prefill);",
                   "    reserve_layers(&r->stream, prefill);")
    header = patch(header, """                for (unsigned kind = 0; kind < 2; ++kind)
                    if (fread(kv_row(r,l,t,kind), sizeof(float), A7_KV, fp)!=A7_KV)
                        fail("truncated prefix");""", """                for (unsigned kind = 0; kind < 2; ++kind) {
                    float tmp[A7_KV];
                    if (fread(tmp, sizeof(float), A7_KV, fp)!=A7_KV) fail("truncated prefix");
                    store_layer(r,l,t,kind,tmp);
                }""")
    src=src[:start]+'#include "bench/kv/tier.h"\n'+header+src[end+len('#include "bench/kv/shadow.h"'):]
    src=patch(src,"    restore(r,prompt);","    set_layers();\n    restore(r,prompt);")
    src=patch(src,"        a7_stream_reserve_kv(&r->stream, position + count);",
              "        reserve_layers(&r->stream, position + count);")
    src=patch(src,"""    float *key = kv_row(r, layer, position, 0);
    float *value = kv_row(r, layer, position, 1);""", "    float key[A7_KV], value[A7_KV];")
    src=patch(src,"    for (unsigned head = 0; head < A7_HEADS; ++head) {",
              """    store_layer(r,layer,position,0,key);
    store_layer(r,layer,position,1,value);
    for (unsigned head = 0; head < A7_HEADS; ++head) {""")
    src=patch(src,"        replace_attention(r, layer, position+1);",
              "        if ((sparse_mask>>layer)&1) replace_attention(r,layer,position+1);")
    src=patch(src,"(uint64_t)(position + count) * A7_KV_BYTES, s->kv_bytes",
              "(uint64_t)(position + count) * (group_bytes/4), s->kv_bytes")
    return src


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("root",type=Path,help="kv-index directory")
    p.add_argument("states",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--case",choices=list(CASES),action="append")
    args=p.parse_args()
    raw=args.root/"raw"
    model=args.model.resolve()
    for f in [model,Path(str(model)+".sums")]:
        if digest(f) not in (raw/"build.txt").read_text().split():
            raise ValueError("wrong weights or index")
    args.out.mkdir(exist_ok=False,parents=True)
    with tempfile.TemporaryDirectory() as temp:
        t=Path(temp)
        src, exe=t/"tier.c", t/"tier"
        src.write_text(program())
        compile_one(src,exe)
        (args.out/"inputs.sha256").write_text("".join(f"{digest(f)}  {f.name}\n" for f in
                                                      (Path(__file__), HERE/"tier.h",src,exe)))
        for name in args.case or CASES:
            r,k=treatments(name)[0][1:]
            job=t/name
            job.mkdir()
            dest=args.out/name
            dest.mkdir()
            state=(args.states/(name+".f32")).resolve()
            if digest(state)!=(raw/name/"state.sha256").read_text().split()[0]:
                raise ValueError("input state")
            (job/"prefix.f32").symlink_to(state)
            ids=(raw/name/"prompt.txt").read_text().split()
            ref=(raw/name/"native.txt").read_text()
            targets = re.findall(r"^TOKEN (\d+) ",ref,re.M)
            if len(ids)!=CASES[name] or not 2<=len(targets)<=DECODE+1:
                raise ValueError("invalid prompt or target count")
            for i,(label,bf,sp,free) in enumerate(variants(name)):
                if i%10==0:
                    print(name,label,flush=True)
                title=f"{bf:06x} {sp:06x} shared {r} {k} {len(targets)-1} {int(free)} "+" ".join(targets)+"\n"
                path=dest/(label+("-free" if free else "-forced")+".txt")
                proc=subprocess.run([exe,*ARGS,model,*ids],input=title,cwd=job,text=True,
                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
                path.write_text("request "+title+proc.stdout)
                if proc.returncode!=0:
                    raise RuntimeError(f"{name} {label}: {proc.stdout[-450:]}")
                hashes=signature(proc.stdout)[1]
                if not free and len(hashes)!=len(targets)-1:
                    raise ValueError("missing replay")
                if label=="control" and hashes!=signature(ref)[1][1:]:
                    raise ValueError("physical KV control differs")
            print(name,i+1,"individual and joint tests completed",flush=True)


if __name__=="__main__":
    main()
