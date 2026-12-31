#!/usr/bin/env python3
"""One functional check of a multi-pass prefill, at the first switch for a 512-token prefix."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import re

from solve import ROOT,require,request,geometry
from joint import NAMES,INPUTS
from check_output import file_hash,signature

P=512
G=17
PROMPT=INPUTS["limit"][0][:P]


def args(control):
    cmd=["--ctx","1024","--new",str(G),"--profile"]
    if control:
        cmd+=["--policy","B6","--fill","first","--batch","8","--cache-mib","64",
              "--pool-kib","65536","--tile-kib","512"]
    return [*cmd,"model.a7q4c",*PROMPT]


def capture(root,build,model,out):
    log=(root/"planner"/"joint"/"build.txt").read_text()
    for name in NAMES:
        require(file_hash(build/name)+"  "+name in log.splitlines(),"use the same binaries as joint capture")
    for suffix in ("",".sums"):
        require(file_hash(Path(str(model)+suffix))+"  model.a7q4c"+suffix in log.splitlines(),"wrong model")
    out.mkdir(exist_ok=False,parents=True)
    with (out/"inputs.sha256").open("x") as f:
        for name in (*NAMES,"boundary.py"):
            path=Path(__file__) if name=="boundary.py" else build/name
            f.write(f"{file_hash(path)}  {name}\n")
    for control in (False,True):
        dst=out/("control.txt" if control else "joint.txt")
        cmd=args(control)
        with dst.open("xb") as f:
            f.write(("args "+" ".join(cmd)+"\n").encode())
            f.flush()
            cmd[cmd.index("model.a7q4c")]=str(model)
            subprocess.run([build/NAMES[int(control)],*cmd],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1800)
        print("Checked",dst.name,flush=True)


def check(root,out):
    from width import choose,records,one,solution
    inputs=(out/"inputs.sha256").read_text().splitlines()
    expected=(root/"planner"/"joint"/"build.txt").read_text().splitlines()
    require(len(inputs)==3 and all(line in expected for line in inputs[:2]) and
            inputs[-1]==file_hash(Path(__file__))+"  boundary.py","boundary identities")
    before=choose(P,G-1)
    after=choose(P,G)
    require(before[1]==512 and after[1]==256,"policy boundary")
    joint=(out/"joint.txt").read_text()
    control=(out/"control.txt").read_text()
    ids,sums=signature(joint)
    require((ids,sums)==signature(control) and len(ids)==len(sums)==G,"boundary outputs")
    shared,_=geometry(root)
    plan=solution(P,G,shared)
    require(plan["prefill"]==2 and one(joint,"joint")==dict(batch="256",pool=str(after[2]),
            scratch=str(plan["scratch"]),planned=str(after[0])),"boundary plan")
    for ref,text,k,total in ((False,joint,256,after[0]),(True,control,8,request(P,G,shared)["b6_first"])):
        require(text.splitlines()[0]=="args "+" ".join(args(ref)),"boundary input")
        require(one(text,"done")["generated"]==str(G) and
                not re.search(r"(?:retries|fallback_rows)=[1-9]",text),"incomplete boundary")
        require([int(row["input"]) for row in records(text,"prefill")]==[k]*(P//k)
                and len(records(text,"decode"))==G-1,"boundary schedule")
        counters=records(text,"traffic")
        require(sum(int(r["read_bytes"]) for r in counters)==total,"boundary traffic")
    print(f"Checked multi-batch prefill at {P} + {G}, {after[0]:,} bytes and {G} outputs")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--model",type=Path)
    p.add_argument("--build",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.model or a.build:
        if not (a.model and a.build and a.out):
            p.error("supply --model, --build and --out for capture")
        capture(a.root,a.build,a.model,a.out)
    check(a.root,a.out or a.root/"planner"/"boundary")
