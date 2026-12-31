#!/usr/bin/env python3
"""One optional host correctness vector. Do not use this for a speed comparison."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
import subprocess

import build
from solve import HERE, ROOT, POOL, bound, batches, groups, request, require, COUNT, geometry

ARGS=["--ctx","32","--new","16","--profile"]
IDS=["12522","5193"]


def file_hash(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def identities(root):
    items=build.source_files()
    expected={"generated/"+name:sha256(content.encode()).hexdigest() for name,content in items.items()}
    for name in ("build.py","pages.h","resize.h","check.c","check_output.py"):
        expected[name]=file_hash(HERE/name)
    files=(root/"sustained-host"/"inputs.sha256").read_text().splitlines()
    expected["model.a7q4c"],expected["model.a7q4c.sums"]=[x[:64] for x in files[1:3]]
    return expected


def capture(root,out,dest,model):
    inputs=identities(root)
    for k,p in (("model.a7q4c",model),("model.a7q4c.sums",Path(str(model)+".sums"))):
        require(file_hash(p)==inputs[k],"wrong model or sums")
    for name in build.source_files():
        require(file_hash(dest/name)==inputs["generated/"+name],"wrong build inputs")
    for name in ("pages.h","resize.h","check.c"):
        require(file_hash(dest/name)==inputs[name],name)
    runner=dest/"a7-qwen-pages"
    for name in ("a7-qwen-pages","check-pages"):
        inputs[name]=file_hash(dest/name)
    out.mkdir(exist_ok=False,parents=True)
    with (out/"build.txt").open("x") as f:
        f.write(" ".join([*ARGS,"model.a7q4c",*IDS])+"\n")
        for name,value in inputs.items():
            f.write(f"{value}  {name}\n")
    for target,cmd in [("addresses",[dest/"check-pages"]),("output",[runner,*ARGS,model,*IDS])]:
        with (out/(target+".txt")).open("xb") as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)


def signature(text):
    return re.findall("^TOKEN .+$",text,re.M),re.findall(" logits=([0-9a-f]+)",text)


def verify(root,folder):
    log=(folder/"build.txt").read_text().splitlines()
    require(log[0]==" ".join([*ARGS,"model.a7q4c",*IDS]),"wrong invocation")
    expected=identities(root)
    known={row[66:]:row[:64] for row in log[1:]}
    require(set(known)==set(expected)|{"a7-qwen-pages","check-pages"} and
            all(known[k]==v for k,v in expected.items()),"build identity")
    require("Verified 1024 reservations, 49152 KV rows" in (folder/"addresses.txt").read_text(),
            "incomplete address checks")
    reference=(root/"sustained-host"/"seq6first.txt").read_text()
    raw=(folder/"output.txt").read_text()
    original=signature(reference)
    require(signature(raw)==original and len(original[0])==len(original[1])==16,
            "token, top five or logit mismatch")
    require("policy=layer-pages fill=first" in raw and "done generated=16" in raw
            and not re.search(r"(?:retries|fallback_rows)=[1-9]",raw),"incorrect execution")
    data=[dict(p.split("=") for p in line.split()[1:])
          for line in raw.splitlines() if line.startswith("traffic ")]
    require(len(data)==16,"incomplete traffic")
    count=0
    for j,((n,_),row) in enumerate(zip(batches(2,16),data)):
        cached,logical,_=bound(n)
        if not j:
            logical+=cached
        expected=dict(pos=n-1 if j else 0,read_bytes=logical,hit_bytes=cached if j else 0,
                      cached=cached,kv_used=COUNT*1024*n,kv_pool=POOL-cached,
                      evicted_pages=COUNT*(groups(n)-1))
        require(all(int(row[k])==v for k,v in expected.items()),"wrong schedule at step "+str(j))
        count+=int(row["read_bytes"])
    require(count==request(2,16,geometry(root)[0])["optimal"],"different total")
    print(f"Matched 16 complete host outputs and the exact {count:,}-byte schedule")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--build",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.build or a.model:
        if not (a.build and a.model and a.out):
            p.error("capture needs --model, --build and a fresh --out")
        capture(a.root,a.out,a.build,a.model)
    verify(a.root,a.out or a.root/"planner"/"check")
