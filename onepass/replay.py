#!/usr/bin/env python3
"""Fixed correctness vectors and byte counters, with no ranking by host time."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import io
import re
import subprocess as sp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/20261226"
STORY = RESULTS / "kv-index/raw/story/prompt.txt"
CASES = {"short":(2,16), "story":(64,2), "cut":(241,3), "switch":(512,17), "last":(1023,2)}
MODEL = ("b9309c09354e5dae4c83c65c02deda5e639bc29d818865e183682491e3344d2d",
         "9934fcf7bb69b2ccb9a3667f4d0b6e3ea3d21132e372f735df6d800a25c07a95")
NAMES = ("a7-qwen-onepass", "b6", "scalar")
CODE = ("model.h kernel.h compact.h compact.c stream.c stream.h layout.c profile.h run.c "
        "weights-check.h onepass/Makefile onepass/main.c onepass/plan.c onepass/plan.h "
        "onepass/dot4.h onepass/replay.py").split()


def check(test, msg):
    if not test:
        raise ValueError(msg)


def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1<<20), b""):
            h.update(b)
    return h.hexdigest()


def args(case, program):
    n,g=CASES[case]
    ids=(STORY.read_text().split() if case=="story" else
         ("12522 5193 264 882 11 1052 572 264 ".split()*128)[:n])
    check(len(ids)==n, "input length")
    options=[] if program!="b6" else (
        "--ctx 1024 --policy B6 --fill first --batch 8 --pool-kib 65536 --cache-mib 64 --tile-kib 512".split())
    return ["--profile","--new",str(g),*options,"model.a7q4c",*ids]


def variants(case):
    return NAMES if case in ("story","cut") else NAMES[:2]


def capture(model, binaries, dest):
    paths=[model,Path(str(model)+".sums")]
    check(tuple(map(digest,paths))==MODEL,"model and checksum table must match the A7 input")
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"inputs.sha256").open("x") as f:
        for name,path in ([("model.a7q4c",paths[0]),("model.a7q4c.sums",paths[1])] +
                          [(name,ROOT/name) for name in CODE] + [(name,binaries/name) for name in NAMES]):
            f.write(f"{digest(path)}  {name}\n")
    for key in CASES:
        for name in variants(key):
            cmd=args(key,name)
            with (dest/f"{key}-{name}.txt").open("xb") as raw:
                raw.write(("args "+" ".join(cmd)+"\n").encode())
                raw.flush()
                cmd[cmd.index("model.a7q4c")]=str(model)
                sp.run([binaries/name,*cmd],stdout=raw,stderr=sp.STDOUT,check=True,timeout=2400)
                raw.write(b"exit rc=0\n")
            print("completed",key,name,flush=True)
        compare(dest,key)


def fields(raw, tag):
    return [dict(x.split("=",1) for x in line.split()[1:]) for line in raw.splitlines()
            if line.startswith(tag+" ")]


def control(raw):
    return re.findall(r"^TOKEN .+$",raw,re.M),re.findall(r" logits=([0-9a-f]{16})",raw)


def account(n,g):
    """Independent count via layer row capacity. First output follows one sweep."""
    all_bytes=24*8386560+76575744
    pool=64<<20
    tile=1040*504
    head=max(0, (n*34964-(8<<20)+tile-1)//tile)*tile
    slab=(pool-head)//96*4
    high=max(pool+34964,pool-head+n*34964)
    check(high<=72<<20 and n+g<=1025, "budget exceeded")
    total=gap=0
    timeline=[]
    for i in range(g):
        old=n+i-1
        hit=head+24*((slab-old*1024)//504*504) if i else 0
        live=head+24*((slab-(old+1)*1024)//504*504)
        slack=pool-live-(old+1)*24576
        check(0<=slack<24*504,"row rounding")
        timeline.append(dict(pos=old if i else 0, read_bytes=all_bytes-hit,
                             hit_bytes=hit, cached=live, kv_used=(old+1)*24576, slack=slack))
        total+=all_bytes-hit
        gap+=pool-hit-old*24576 if i else 0
    plan=dict(prompt=n,outputs=g,body=pool-head,head=head,slab=slab,scratch=n*34964,arena=high,
              reserve=8<<20,planned=total,gap=gap)
    return plan,timeline


def onepass(raw,n,g):
    plan,traffic=account(n,g)
    check(fields(raw,"onepass")==[{k:str(v) for k,v in plan.items()}],"allocation")
    check(int(fields(raw,"ready")[0]["estimate"])<=80<<20,"explicit memory")
    steps=fields(raw,"traffic")
    check(len(steps)==g and len(fields(raw,"prefill"))==1 and
          int(fields(raw,"prefill")[0]["input"])==n and len(fields(raw,"decode"))==g-1,"batch")
    for row,observed in zip(traffic,steps):
        check(all(int(observed[k])==v for k,v in row.items()),"counter mismatch")
    return plan


def compare(folder,case):
    n,g=CASES[case]
    totals={}
    signatures=[]
    for program in variants(case):
        stem=f"{case}-{program}"
        raw=(folder/(stem+".txt")).read_text()
        check(raw.splitlines()[0]=="args "+" ".join(args(case,program)) and raw.endswith("exit rc=0\n"),stem)
        check(int(fields(raw,"done")[0]["generated"])==g and
              not re.search(r"(?:retries|fallback_rows)=[1-9]",raw),stem+" completion")
        seq=control(raw)
        check(len(seq[0])==len(seq[1])==g,stem+" logit coverage")
        signatures.append(seq)
        if program=="b6":
            info=fields(raw,"plan")[0]
            check(info["policy"]=="B6" and info["fill"]=="first" and int(info["preload_bytes"])==0
                  and int(info["pool_bytes"])==64<<20 and len(fields(raw,"prefill"))==(n+7)//8,stem)
        else:
            plan=onepass(raw,n,g)
        totals[program]=sum(int(row["read_bytes"]) for row in fields(raw,"traffic"))
    check(all(sig==signatures[0] for sig in signatures),case+" ID, top five or all-vocabulary checksum")
    return dict(case=case,prompt=n,outputs=g,programs=len(signatures),b6=totals["b6"],
                onepass=totals[NAMES[0]],head=plan["head"],peak_arena=plan["arena"],gap=plan["gap"])


def verify(folder):
    sources={line[66:]:line[:64] for line in (folder/"inputs.sha256").read_text().splitlines()}
    check(set(sources)==set(CODE+list(NAMES)+["model.a7q4c","model.a7q4c.sums"]) and
          all(sources[k]==digest(ROOT/k) for k in CODE) and
          tuple(sources["model.a7q4c"+s] for s in ("",".sums"))==MODEL,"build input mismatch")
    rows=[compare(folder,case) for case in CASES]
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--binaries",type=Path,default=ROOT/"out/onepass")
    a=p.parse_args()
    if a.model:
        capture(a.model.resolve(),a.binaries.resolve(),a.folder)
    table=verify(a.folder)
    if a.model:
        (a.folder/"summary.csv").write_text(table)
    check((a.folder/"summary.csv").read_text()==table,"summary")
    print(table,end="")
