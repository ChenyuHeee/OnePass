#!/usr/bin/env python3
"""Run the frozen split-store code under ASan and UBSan in a local Linux environment."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import split
from audit import checks, require
from capture import ARGS, HERE, ROOT, digest
from check_host import FLAGS
from layers import records


def choices(src):
    yield from split.settings(src/"pilot")
    # Unbalanced individual masks leave 47 full-width rows.
    yield "K09",(1<<8,0)
    yield "V01",(0,1)


def run(folder,model,states,out):
    inputs=checks(folder/"raw"/"build.txt")
    sums=Path(str(model)+".sums")
    for f in (model,sums):
        require(digest(f)==inputs[f.name],f.name)
    ids,targets,_,h=split.inputs(folder,"voyage")
    state=states/"voyage.f32"
    require(digest(state)==h,"reference KV prefix")
    out.mkdir(exist_ok=False,parents=True)
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        source=tmp/"split.c"
        source.write_text(split.decoder())
        exe=tmp/"decoder"
        subprocess.run(["cc",*FLAGS,"-o",exe,source,"layout.c","stream.c","compact.c","-lm"],
                       cwd=ROOT,check=True)
        files=[HERE/"check_split.py",source,exe,model,sums,state]
        (out/"build.txt").write_text(subprocess.check_output(["cc","--version"],text=True)
                +" ".join(FLAGS)+"\n"+" ".join(ARGS)+"\n"
                +"".join(f"{digest(f)}  {f.name}\n" for f in files))
        for label,mask in choices(folder/"split"):
            job=tmp/label
            job.mkdir()
            (job/"prefix.f32").symlink_to(state)
            request=split.request(mask,False,targets)
            proc=subprocess.run([exe,*ARGS,model,*ids],input=request+"\n",cwd=job,timeout=180,
                                text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            text=f"request {request}\n{proc.stdout}exit rc={proc.returncode}\n"
            (out/(label+".txt")).write_text(text)
            require(proc.returncode==0 and len(records(text,"choice"))==split.STEPS,label)
            require((job/"logits.f32").stat().st_size==4*split.STEPS*split.VOCAB,"wrong shape")
            print(label,"clean exit",flush=True)


def verify(folder):
    saved=folder/"split"/"sanitizer"
    log=saved/"build.txt"
    versions=checks(log)
    inputs=checks(folder/"raw"/"build.txt")
    _,targets,_,state=split.inputs(folder,"voyage")
    require(versions["check_split.py"]==digest(HERE/"check_split.py") and
            versions["split.c"]==sha256(split.decoder().encode()).hexdigest() and
            versions["voyage.f32"]==state and "decoder" in versions,"sanitizer build")
    for name in ("reference.a7q4c","reference.a7q4c.sums"):
        require(versions[name]==inputs[name],"model identity")
    require(all(" ".join(v) in log.read_text().splitlines() for v in (ARGS,FLAGS)),"flags")
    paths={"build.txt"}
    for label,mask in choices(folder/"split"):
        path=saved/(label+".txt")
        paths.add(path.name)
        text=path.read_text()
        require(text.splitlines()[0]=="request "+split.request(mask,False,targets) and
                text.endswith("exit rc=0\n") and
                not any(v in text for v in ("Sanitizer","runtime error:","ERROR:")),"sanitizer result")
        run="pilot" if label in ("K09","V01") else "paired"
        base=(folder/"split"/run/"voyage"/(label+"-forced.txt")).read_text()
        for kind,keys in (("traffic","pos kv_used kv_pool evicted hit_bytes cached read_bytes"),
                          ("choice","step input target"),("decode","pos retries fallback_rows")):
            current,reference=(records(s,kind) for s in (text,base))
            require(len(current)==len(reference)==split.STEPS and
                    all(a[k]==b[k] for a,b in zip(current,reference) for k in keys.split()),
                    "sanitizer split comparison")
    require({p.name for p in saved.iterdir()}==paths,"split sanitizer coverage")
    print("Verified all eight joint policies and two single-width masks under ASan/UBSan")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for field in ("folder","model","states","out"):
        p.add_argument(field,type=Path)
    args=p.parse_args()
    run(args.folder.resolve(),args.model.resolve(),args.states.resolve(),args.out.resolve())
