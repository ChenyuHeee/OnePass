#!/usr/bin/env python3
"""Verify the already completed SD backups against the host via the board UART."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import os
import re
import sys

HERE=Path(__file__).resolve().parent
BASE="/mnt/sd/workspace/qwen-a7"


JOBS={"pair":["new","b6"],"reverse":["b6","new"],"control":["scalar"],
      "cut":["new"],"probe":["dots"],"cache":["window"],"pages":["pages"],
      "early":["lanes"],"late":["lanes"],"longer":["lanes"],"rowfit":["row"],"storage":["path"],
      "sector":["s1","f1","d1","d2","f2","s2"], "word":["b1","w1","w2","b2"],
      "initial":["b6"],"single":["word"],"micro":["twin"],"combined":["twin"]}


def check_archive(name,folder):
    files=JOBS[name]
    console=(folder/(name+".console")).read_text()
    if (folder/(name+".rc")).read_text().strip()!="0":
        raise ValueError("driver did not complete successfully")
    found=re.findall(r"^archive=(a7bench\.[a-zA-Z0-9]{6}\."+name+r"\.onepass)$",console,re.M)
    if len(found)!=1:
        raise ValueError("unexpected SD archive")
    names=[name+"-"+p+".txt" for p in files]
    return found[0], names


def collect(uart,folder,name):
    archive,names=check_archive(name,folder)
    expected=[(sha256((folder/n).read_bytes()).hexdigest(),n) for n in names]
    command=f"(cd {BASE}/{archive} && cat inputs.sha256 && sha256sum {' '.join(names)})"
    text=uart.cmd(command,limit=40)
    lines=text.splitlines()
    if lines[-len(names):]!=[f"{h}  {file}" for h,file in expected]:
        raise ValueError(f"SD and local copies differ for {archive}")
    path=folder/(name+".sd")
    output="archive="+archive+"\n"+text+"\n"
    if not path.exists():
        with path.open("x") as f:
            f.write(output)
    if path.read_text()!=output:
        raise ValueError("prior record differs")
    print(f"{name}: {len(names)} finished process logs matched the SD card")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("labels",nargs="+",choices=sorted(JOBS))
    cli.add_argument("--port",default=os.environ.get("A7_UART"))
    a=cli.parse_args()
    if not a.port:
        cli.error("set A7_UART or pass --port")
    sys.path.insert(0,str(HERE.parent/"memory"))
    from uart import Console
    with Console(a.port,0.010) as board:
        for name in a.labels:
            collect(board,a.folder,name)
