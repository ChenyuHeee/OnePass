#!/usr/bin/env python3
"""Check the H kernel, instruction run lengths and the optional reversed A7 comparison."""
from argparse import ArgumentParser
from decimal import Decimal as D
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import bz2
import csv
import io
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/"results/20261230-word"
SECTOR=HERE.parent/"sector"


def source(label,file):
    spec=spec_from_file_location(label,file)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


word=source("word_source",HERE/"materialize.py")
slots=source("slot_audit",HERE/"slot_audit.py")
sys.path.insert(0,str(SECTOR))
g=source("sector_review",SECTOR/"verify.py")
trace=source("instruction_accounting",ROOT/"onepass/trace.py")
from bounds import as_csv
from replay import MODEL, check, digest, control
from stage import hashes

ORDER=("b1","w1","w2","b2")
KIND={"b":"byte","w":"word"}
PROGRAM=g.PROGRAM


def instructions(folder, binary=None):
    raw=trace.verify(folder,binary)
    rows=list(csv.DictReader(io.StringIO(raw)))
    result=[]
    for n in (14,76):
        input_pc=trace.load_pcs(folder,n)
        stream=trace.original(input_pc)
        pc_hash=hashes(folder/f"rv32-{n}.sha256")
        from hashlib import sha256
        check(pc_hash[f"rv32-{n}.pc"]==sha256(stream).hexdigest() and
              pc_hash[f"rv32-{n}.pc.bz2"]==sha256(bz2.compress(stream)).hexdigest(),"PC evidence")
        check((folder/f"count-{n}.txt").read_bytes()==(ROOT/f"results/onepass/rv32/count-{n}.txt").read_bytes(),
              "four outputs differ from sealed control")
        a,h=[x for x in rows if int(x["groups"])==n]
        check(a["kernel"]=="single_four" and h["kernel"]=="together_four","counter ABI")
        check(int(a["lbu"])-int(h["lbu"])==n*4*32 and int(a["left12"])==n*4*32
              and int(h["left12"])==0,"unexpected nibble path")
        for key in ("instructions","loads","stores","sp_loads","sp_stores","multiplies","lbu","left12"):
            x,y=int(a[key]),int(h[key])
            result.append(dict(width=64*n,independent_calls=4,metric=key,byte=x,word=y,
                               saved=x-y,reduction_pct=f"{D(x-y)*100/x:.5f}" if x else ""))
    return result


def offline(folder,binaries=None):
    b=hashes(folder/"build.txt")
    with TemporaryDirectory() as d:
        stage=Path(d)/"src"
        word.stage(stage)
        for name in word.BASE:
            check(digest(stage/name)==b[name],"source "+name)
    check(tuple(b["/in/model.a7q4c"+s] for s in ("",".sums"))==MODEL and
          b["/src-inject.py"]==digest(SECTOR/"inject.py") and
          b["/in/cut.ids"]==digest(g.CUT/"cut.ids"),"inputs")
    check(b[PROGRAM]+"  word" in (HERE/"word.sh").read_text(),"pinned executable")
    check((folder/"faults.txt").read_bytes()==(g.DATA/"raw/validation/faults.txt").read_bytes(),"fault positions")
    if binaries:
        for name in ("a7-qwen-onepass","count","check"):
            check(digest(binaries/name)==b["/out/bin/"+name],"binary "+name)
    counts=instructions(folder,binaries/"count" if binaries else None)
    check_readers(folder)
    return b[PROGRAM],{"instructions.csv":as_csv(counts)}


def check_readers(folder, prefix=""):
    """Recheck short and handoff inputs under the same tests for H and I."""
    for platform in ("qemu","sanitize","tsan"):
        ref=g.reference(platform)
        names=["direct-fault"]
        if platform!="tsan":
            check((folder/(platform+"-check.txt")).read_text()==
                  prefix+"1024 bitwise dot comparisons passed, including zero and fallback scales\n"
                  "1024 word row comparisons and 46080 centered group checks passed\n"
                  "524800 layouts, 9216 complete matrix walks, max unused 11968 bytes\n","comparisons")
            names+=["byte-stock","byte-direct","stock","framed","direct","framed-fault"]
        for name in names:
            mode=name.removeprefix("byte-").removesuffix("-fault")
            method="byte" if name.startswith("byte-") else "word"
            fault=name.endswith("fault")
            model="--sums model.a7q4c.sums --fallback model.a7q4c /tmp/faulty" if fault else "model.a7q4c"
            log=(folder/(platform+"-"+name+".txt")).read_text()
            check(log.splitlines()[0]==f"args --profile --new 4 --dot {method} --reader {mode} {model} 12522 5193"
                  and g.r.single(log,"dot")=={"single":method} and log.endswith("exit rc=0\n"),"command")
            g.validate(log,mode,ref,offline=True,damaged=fault)
    abort=(folder/"qemu-abort.txt").read_text()
    check(g.r.single(abort,"dot")=={"single":"word"} and "unverified weight row at offset 4165504\n" in abort
          and abort.endswith("stream: weight row still disagrees with its checksum after rereading\nexit rc=1\n")
          and not control(abort)[0],"missing backup")
    cut=(folder/"qemu-cut.txt").read_text()
    check(cut.splitlines()[0].split()==["args","--profile","--new","3","--dot","word","--reader","direct",
                                         "model.a7q4c",*(g.CUT/"cut.ids").read_text().split()]
          and g.r.single(cut,"dot")=={"single":"word"},"scalar tail and handoff")
    g.validate(cut,"direct",control((g.CUT/"b6.txt").read_text()),241,3,offline=True)


def paired(runs):
    changes=[]
    good=True
    for turn in ("1","2"):
        a,b=runs["b"+turn],runs["w"+turn]
        check(a["mode"]==b["mode"] and a["decode_payload"]==b["decode_payload"] and
              a["decode_issued"]==b["decode_issued"],"unmatched inputs or reader")
        if a["bypasses"] or b["bypasses"] or D(b["decode_s"])>=D(a["decode_s"]):
            good=False
        for k in ("first_s","total_s","decode_s","decode_matvec_s","decode_wait_s","decode_read_s",
                  "decode_worker_cpu_s","decode_mib","decode_requests","peak_rss_mib"):
            x,y=D(a[k]),D(b[k])
            if x<=0 or y<0:
                continue
            changes.append(dict(turn=turn,reader=a["mode"],metric=k,byte=x,word=y,saved=x-y,
                           reduction_pct=f"{100*(x-y)/x:.5f}",ratio=f"{x/y:.5f}" if y else ""))
    return changes,good


def board(folder,sha,reader):
    archive,names=g.r.check_archive("word",folder)
    check(names==["word-"+key+".txt" for key in ORDER],"word files")
    console,receipt=folder/"word.console",folder/"word.sd"
    text=console.read_text()
    ids={"word":sha,"word.sh":digest(HERE/"word.sh"),**{name:digest(folder/name) for name in names}}
    starts=re.findall(r"^start (\w+) (\d+)$",text,re.M)
    check(tuple(key for key,_ in starts)==ORDER and hashes(console)==hashes(receipt)==ids and
          receipt.read_text().splitlines()[0]=="archive="+archive and
          text.splitlines()[-1]=="word complete word","SD copy or order")
    runs={}
    steps=[]
    stop=0
    base="/mnt/sd/workspace/qwen-a7/qwen2.5.reference.a7q4"
    for (key,epoch),file in zip(starts,names,strict=True):
        raw=(folder/file).read_text()
        case=g.r.single(raw,"case")
        method=KIND[key[0]]
        check(case["program"]=="word" and case["key"]==key and case["reader"]==reader and
              case["dot"]==method and case["swappiness"]=="60" and case["readahead_kib"]=="128" and
              g.r.single(raw,"dot")=={"single":method} and raw.splitlines()[1]==
              f"args --profile --new 4 --dot {method} --reader {reader} --cold --fallback {base} {base}c 12522 5193",
              "board comparison settings")
        run,step=g.measure(raw,key,reader)
        check(stop<=int(epoch)<=run["start"]<=int(epoch)+2,"clock order")
        stop=run["stop"]
        runs[key]=dict(dot=method,**run)
        steps.extend(dict(dot=method,**s) for s in step)
    changes,good=paired(runs)
    return {"runs.csv":as_csv(list(runs.values())),"steps.csv":as_csv(steps),
            "device-delta.csv":as_csv(g.extents.observed(steps)),
            "paired.csv":as_csv(changes),"decision.txt":"word_decode_pass="+str(int(good))+"\n"}


def reader_for(folder):
    # Use G's actual outputs, never a hand-picked reader.
    identity=hashes(g.DATA/"raw/validation/build.txt")[PROGRAM]
    table=g.board(folder,identity)
    return "direct" if table["decision.txt"]=="direct_decode_pass=1\n" else "stock"


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    modes=cli.add_mutually_exclusive_group()
    modes.add_argument("--build",type=Path)
    modes.add_argument("--session",type=Path)
    modes.add_argument("--preview",action="store_true")
    modes.add_argument("--emit",action="store_true")
    modes.add_argument("--seal",action="store_true")
    cli.add_argument("--binaries",type=Path)
    opt=cli.parse_args()
    raw=DATA/"raw"
    sha,tables=offline(opt.build or raw/"validation",opt.binaries)
    print("Dot products, instruction trace, row splits, recovery and RV32 handoff verified.")
    if opt.build:
        print(tables["instructions.csv"],end="")
        raise SystemExit
    if opt.session or (raw/"word.sd").is_file():
        tables.update(board(opt.session or raw,sha,reader_for(opt.session or g.DATA/"raw")))
        if not opt.session:
            tables.update(slots.audit(g,g.DATA/"raw",raw,ORDER))
    elif not opt.preview:
        check((DATA/"NO_BOARD.md").is_file(),"A7 comparison not collected")
    if opt.session or opt.preview:
        for name in ("instructions.csv","runs.csv","decision.txt"):
            if name in tables:
                print(tables[name],end="")
        raise SystemExit
    for name,data in tables.items():
        p=DATA/name
        if opt.emit and not p.exists():
            with p.open("x") as f:
                f.write(data)
        check(p.read_bytes()==data.encode(),"unexpected "+name)
    # A later board group can still be running when the report first uses this table.
    if opt.emit and not (DATA / "SHA256SUMS").exists():
        print("Verified derived tables. Sealing is a separate step.")
        raise SystemExit
    paths={g.DATA/"SHA256SUMS",ROOT/"onepass/trace.py"}
    for folder in (DATA,HERE):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.name not in ("SHA256SUMS",".DS_Store"))
    inventory="".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    manifest=DATA/"SHA256SUMS"
    if opt.seal:
        with manifest.open("x") as f:
            f.write(inventory)
    if not opt.emit or manifest.exists():
        check(manifest.read_text()==inventory,"word evidence")
    print("Confirmed the word-dot evidence chain.")
