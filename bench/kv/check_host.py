#!/usr/bin/env python3
"""Sanitizer checks for decoder replays, compact rows and modified weight placement."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys

from capture import ROOT, ARGS, digest
from decode import source
from layerprobe import program
from redistribute import layout

FLAGS=["-std=c11","-I.","-Wall","-Wextra","-Werror","-O1","-g","-pthread","-ffp-contract=off",
       "-fno-sanitize-recover=all","-fsanitize=address,undefined","-fno-omit-frame-pointer"]
JOBS={"decoder":["grouped-256-64","rows-128-64","shared-256-64"],
      "tier":["control","bf16-all","bf16-middle","blocks-middle"]}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("states",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    meta=a.root/"kv-index"
    st=(a.states/"voyage.f32").resolve()
    model=a.model.resolve()
    raw=meta/"raw"/"voyage"
    ids=(raw/"prompt.txt").read_text().split()
    sums=Path(str(model)+".sums")
    expected=(meta/"raw"/"build.txt").read_text().split()
    if digest(st)!=(raw/"state.sha256").read_text().split()[0] or any(
            digest(item) not in expected for item in (model,sums)):
        raise ValueError("different model or prefix")
    env=os.environ.copy()
    if sys.platform=="darwin" and not env.get("SDKROOT"):
        env["SDKROOT"]=subprocess.check_output(
            ["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
    a.out.mkdir(exist_ok=False,parents=True)
    with TemporaryDirectory() as tmp, (a.out/"build.txt").open("x") as logs:
        subprocess.run(["cc","--version"],stdout=logs,check=True)
        logs.write(" ".join(FLAGS)+"\n"+" ".join(ARGS)+"\n")
        logs.flush()
        t=Path(tmp)
        (t/"prefix.f32").symlink_to(st)
        alt=t/"byte-layout.c"
        alt.write_text(layout())
        for mode,names in JOBS.items():
            code=t/(mode+".c")
            exe=t/mode
            code.write_text(program() if mode=="tier" else source())
            subprocess.run(["cc",*FLAGS,"-o",exe,code,alt,"stream.c","compact.c","-lm"],
                           cwd=ROOT,check=True,env=env)
            for f in (code,exe):
                logs.write(f"{digest(f)}  {f.name}\n")
            logs.flush()
            for name in names:
                directory="layer-runs" if mode=="tier" else "decodes"
                ref=(meta/directory/"voyage"/(name+"-forced.txt")).read_text().splitlines()[0]
                proc=subprocess.run([exe,*ARGS,model,*ids],input=ref.removeprefix("request ")+"\n",
                                    text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                    cwd=t,env=env,timeout=300)
                (a.out/(name+".txt")).write_text(ref+"\n"+proc.stdout+f"exit rc={proc.returncode}\n")
                if proc.returncode or proc.stdout.count("choice step=")!=8:
                    raise ValueError(f"{name}: {proc.stdout[-250:]}")
                print(name,"8 decoder steps checked",flush=True)
        for f in (Path(__file__),alt,st,model,sums):
            logs.write(f"{digest(f)}  {f.name}\n")


if __name__=="__main__":
    main()
