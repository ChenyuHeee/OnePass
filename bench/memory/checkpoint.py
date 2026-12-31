#!/usr/bin/env python3
"""Index the 2026-12-27 local captures. Keep partial and unpaired data out of group medians."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re
import shutil

from analyze import extract, one, read_case, require, write_table
from detail import examine, tiles_from
from effects import contrasts, load
from host import digest
from persist import identity

CLOSED = ("core","extra","matched","sustain")
DEEP = ("deep-h1-deep4.txt","deep-h1-deep6.txt","deep-h2-deep6.txt")
TABLES = ("runs","phases","layers","recoveries","h1-pair","index","coverage")
MANIFEST = "f1291053e9da0b41de091c80494e0edfd0f868c6566414304940b5c4e92fe04c"


def original(root,out):
    """Restore the exact 67-run archive without needing a Git clone or duplicated raw logs."""
    seal = root/"CHECKPOINT.sha256"
    require(digest(seal)==MANIFEST,"changed Dec 27 manifest")
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(seal,out/seal.name)
    saved = root/"checkpoint"/"original"
    for line in seal.read_text().splitlines():
        expected,name = line.split("  ",1)
        src = saved/name if (saved/name).is_file() else root/name
        require(not src.is_symlink() and digest(src)==expected,"changed checkpoint file "+name)
        dst = out/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    return out


def check_fragments(raw,runner):
    """Validate the two append-only streams independently. No synthesized exit status."""
    files = [raw/f"deep-console-{i}.partial" for i in (1,2)]
    fragments = [raw/f"deep-h2-deep4-{n}.partial" for n in (32,48,56)]
    expected = [f"{digest(p)}  {p.name}" for p in files+fragments]
    require((raw/"uart.sha256").read_text().splitlines()==expected,"UART checkpoint checksum")
    require(set(raw.glob("*.partial"))==set(files+fragments),"unexpected checkpoint")
    first,last = [p.read_bytes() for p in files]
    require(last.startswith(first) and last!=first,"console prefixes")
    console = last.decode("ascii")
    for name,value in (("runner",runner),("deep.sh",identity("deep.sh"))):
        require([v for v,n in re.findall(r"^([0-9a-f]{64})  (\S+)$",console,re.M) if n==name]
                ==[value,value],"deep checkpoint "+name)
    require(re.findall(r"^begin (\S+) ",console,re.M)==["deep-h1","deep-h2"] and
            re.findall(r"^end (\S+) ",console,re.M)==["deep-h1"],"completed deep rounds")
    require(re.findall(r"^start (\S+) ",console,re.M)==["deep4","deep6","deep6","deep4"],
            "long prompt execution order")
    require(re.findall(r"^(\w+)  (\S+\.txt)$",first.decode("ascii"),re.M)==
            re.findall(r"^(\w+)  (\S+\.txt)$",console,re.M)[:2],"first checkpoint coverage")
    starts = re.findall(r"^start deep4 (\d+)$",console,re.M)
    previous = b""
    for end,path in zip((32,48,56),fragments):
        data = path.read_bytes()
        require(data.startswith(previous),"fragment prefix")
        previous = data
        text = data.decode("ascii")
        case = one(text,"case")
        require(case["epoch"]==starts[-1] and case["tag"]=="deep4" and
                one(text,"plan")["policy"]=="B4","partial run identity")
        require(not any(extract(text,k) for k in ("TOKEN","decode","done","exit")),"completed fragment")
        pre,traffic = extract(text,"prefill"),extract(text,"traffic")
        require([(int(p["pos"]),int(p["input"])) for p in pre]==[(i,8) for i in range(0,end,8)]
                and [int(p["kv_used"]) for p in traffic]==[i*24576 for i in range(8,end+1,8)],
                "partial KV progress")
    return console


def deep_runs(root,runner):
    raw = root/"board"
    console = check_fragments(root/"checkpoint"/"raw",runner)
    entries = re.findall(r"^([0-9a-f]{64})  (\S+\.txt)$",console,re.M)
    require([f for _,f in entries]==list(DEEP) and {p.name for p in raw.glob("deep-*.txt")}==set(DEEP),
            "three completed long prompt files required")
    require(not any((raw/n).exists() for n in ("deep.console","deep.rc","slots.rc","sd.rc"))
            and not (root/"slots"/"board").exists(),"new board run present, use a separate archive")
    tiles = tiles_from(root/"tiles.csv")
    runs,phases,errors,layers = [],[],[],[]
    for expected,name in entries:
        path = raw/name
        require(digest(path)==expected,"long prompt console checksum "+name)
        r,_ = read_case(path)
        require(r["tag"]==path.stem.split("-")[-1],"deep filename vs policy")
        footer = path.read_text().splitlines()[-2:]
        require(len(footer)==2 and "\n".join(footer+[expected+"  "+name]) in console,
                "console vs process footer")
        p,e,l = examine(path,tiles,root/"host")
        runs.append(r)
        phases.extend(p)
        errors.extend(e)
        layers.extend(l)
    return runs,phases,layers,errors


def build(root,out):
    cross = (root/"quality"/"raw"/"cross.txt").read_text()
    runner, = re.findall(r"^([0-9a-f]{64})  /out/a7-qwen$",cross,re.M)
    deep,details,layers,errors = deep_runs(root,runner)
    h1 = [r for r in deep if r["file"].startswith("deep-h1-")]
    pairs = contrasts(h1)
    require(len(pairs)==6 and all(row["n"]==1 for row in pairs),"one completed pair required")
    index = []
    for folder in (root,root/"sustained",None):
        runs = load(folder/"runs.csv") if folder else deep
        phases = load(folder/"phases.csv") if folder else details
        for run in runs:
            file = run["file"]
            suite,rd,tag = file[:-4].split("-")
            require((suite in CLOSED if folder else file in DEEP) and run["tag"]==tag,"wrong source")
            steps = [p for p in phases if p["file"]==file]
            n = sum(bool(p["logits"]) for p in steps)
            length = sum(int(p["input"]) for p in steps if p["phase"]=="prefill")
            state = "closed" if folder else ("pair" if rd=="h1" else "unpaired")
            index.append(dict(suite=suite,round=rd,tag=tag,status=state,policy=run["policy"],
                inputs=length,outputs=n,phases=len(steps),
                **{k:run[k] for k in ("first_s","decode_s","total_s","peak_rss_mib","mmc_mib","evicted")},
                suspect_rows=sum(int(p["retry_rows"]) for p in steps),
                **{k:run[k] for k in ("retries","fallback_rows","oom")},
                file="board/"+file,sha256=digest(root/"board"/file)))
    require(len({r["file"] for r in index})==len(index)==67,"missing or repeated row")
    require(Counter(r["suite"] for r in index)==dict(core=21,extra=18,matched=9,sustain=16,deep=3),
            "checkpoint coverage")
    coverage = []
    for suite in (*CLOSED,"deep"):
        group = [r for r in index if r["suite"]==suite]
        coverage.append(dict(suite=suite,completed=len(group),
            paired_rounds=len({r["round"] for r in group if r["status"]!="unpaired"}),
            **{k:sum(int(r[k]) for r in group) for k in
               ("phases","outputs","suspect_rows","retries","fallback_rows","oom")}))
    out.mkdir(parents=True,exist_ok=True)
    for key,rows in zip(TABLES,(deep,details,layers,errors,pairs,index,coverage)):
        write_table(out/(key+".csv"),rows)
    print("Checkpoint: 64 closed-suite runs + 1 complete pair + 1 unpaired B6. Five partial files excluded.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--restore",type=Path,help="restore the complete historical checkpoint into a new directory")
    args = p.parse_args()
    if args.restore:
        original(args.root,args.restore)
    else:
        build(args.root,args.out or args.root/"checkpoint")
