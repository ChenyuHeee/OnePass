#!/usr/bin/env python3
"""Keep the B6 eviction sizes, rebalance layers by resident bytes and verify the whole model."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys
import tempfile

from capture import ARGS, FLAGS, ROOT, HERE, digest, patch, run, signature
from holdout import FIXED
from inputs import CASES
from layerprobe import program
from decode import treatments


def layout():
    code=(ROOT/"layout.c").read_text()
    code=patch(code,"void a7_stream_plan(Stream *s,", '#include "bench/kv/balance.h"\n\nvoid a7_stream_plan(Stream *s,')
    return patch(code,"    place(s, p, classifier);","""    place(s, p, classifier);
    if (p->policy==A7_SHARED) allocate_by_bytes(s,classifier);""")


def compile_alt(src,layout_file,path):
    env=os.environ.copy()
    if sys.platform=="darwin" and not env.get("SDKROOT"):
        env["SDKROOT"]=subprocess.check_output(
            ["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
    subprocess.run(["cc",*FLAGS,"-o",path,src,"stream.c",layout_file,"compact.c","-lm"],
                   cwd=ROOT,env=env,check=True)


def execute(args):
    model=args.model.resolve()
    root=args.root.resolve()
    target=args.out.resolve()
    target.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        code=temp/"byte-layout.c"
        code.write_text(layout())
        packed=temp/"tier.c"
        packed.write_text(program())
        app=temp/"alt"
        tier=temp/"joint"
        compile_alt("run.c",code,app)
        compile_alt(packed,code,tier)
        files=[Path(__file__),HERE/"balance.h",model,Path(str(model)+".sums"),code,packed,app,tier]
        (target/"inputs.sha256").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files))
        for name in CASES:
            raw=root/"raw"/name
            ids=list(map(int,(raw/"prompt.txt").read_text().split()))
            ref=signature((raw/"native.txt").read_text())
            dest=target/name
            dest.mkdir()
            job=temp/name
            job.mkdir()
            state=(args.states/(name+".f32")).resolve()
            if digest(state)!=(raw/"state.sha256").read_text().split()[0]:
                raise ValueError("wrong prefill")
            (job/"prefix.f32").symlink_to(state)
            targets=[line.split()[1] for line in ref[0]]
            r,k=treatments(name)[0][1:]
            for label,bf in FIXED.items():
                title=f"{bf:06x} 000000 shared {r} {k} {len(targets)-1} 0 "+" ".join(targets)+"\n"
                proc=subprocess.run([tier,*ARGS,model,*map(str,ids)],cwd=job,text=True,input=title,
                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
                fname=label+"-forced.txt"
                (dest/fname).write_text("request "+title+proc.stdout)
                expected=(root/"layer-runs"/name/fname).read_text()
                if proc.returncode or signature(proc.stdout)[1]!=signature(expected)[1]:
                    raise ValueError(f"changed logits {name} {label}: {proc.stdout[-300:]}")
            print(name,"three matched decode checks",flush=True)
            # One full pass at each length, including all prefill eviction boundaries.
            if name!="voyage":
                if run(app,model,ids,dest/"full.txt",job)!=ref:
                    raise ValueError("full run changed outputs")
                print(name,"full inference matched",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("root",type=Path,help="kv-index folder")
    p.add_argument("states",type=Path)
    p.add_argument("out",type=Path)
    execute(p.parse_args())
