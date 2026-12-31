#!/usr/bin/env python3
"""Cross-check the 2x4 assembly, optional real probe and the final composition."""
from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import bz2
import csv
import io
import re
import struct
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/"results/20261230-twin"
LANES=ROOT/"results/20261230-lanes"
spec=spec_from_file_location("word_review",HERE.parent/"word/verify.py")
w=module_from_spec(spec)
spec.loader.exec_module(w)
shape=w.source("pair_shape",HERE/"shape.py")
stage=w.source("twin_source",HERE/"materialize.py")
g=w.g
r=g.r
from replay import MODEL, STORY, check, control, digest, fields
from stage import hashes
from bounds import as_csv

CHECKS="6144 paired outputs and 276480 unsigned group sums passed\n"


def loops(folder, binary):
    def code(path):
        return [(int(pc,16),int(word,16)) for pc,word in
                re.findall(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s",path.read_text(),re.M)]
    words={int(v["address"],16):int(v["word"],16) for v in
           csv.DictReader(io.StringIO((folder/"opcodes.csv").read_text()))}
    if binary:
        va,segment=w.trace.text_segment(binary)
    for name in ("single","twin"):
        instructions=code(folder/(name+".asm"))
        check(len(instructions)>500,"truncated assembly")
        for pc,word in instructions:
            check(words.get(pc)==word,"instruction absent from dynamic trace")
            if binary:
                check(struct.unpack_from("<I",segment,pc-va)[0]==word,"ELF mismatch")


def instructions(folder,binary=None):
    data=w.trace.verify(folder,binary)
    loops(folder,binary)
    result=[]
    rows=list(csv.DictReader(io.StringIO(data)))
    for n in (14,76):
        stream=w.trace.original(w.trace.load_pcs(folder,n))
        pcs=hashes(folder/f"rv32-{n}.sha256")
        for suffix,body in (("",stream),(".bz2",bz2.compress(stream))):
            check(pcs[f"rv32-{n}.pc"+suffix]==sha256(body).hexdigest(),"compressed PC reproduction")
        ref=(ROOT/f"results/onepass/rv32/count-{n}.txt").read_text().split(" identical")[0]
        check(re.fullmatch(ref+r"[0-9a-f]{32} identical\n",(folder/f"count-{n}.txt").read_text()),
              "eight outputs")
        x,y=[v for v in rows if int(v["groups"])==n]
        check(x["kernel"]=="single_four" and y["kernel"]=="together_four" and
              int(x["lbu"])-int(y["lbu"])==64*n and int(x["left12"])==64*n and int(y["left12"])==0
              and x["multiplies"]==y["multiplies"],"multiplication or byte coverage")
        for k in ("instructions","loads","stores","sp_loads","sp_stores","multiplies","lbu","left12"):
            a,b=int(x[k]),int(y[k])
            result.append(dict(width=n*64,outputs=8,metric=k,separate=a,twin=b,saved=a-b,
                          reduction_pct=f"{100*D(a-b)/a:.5f}" if a else ""))
    check(all(item["saved"]>0 for item in result if item["metric"] in ("instructions","loads")),
          "insufficient improvement to justify the real probe")
    return result


def probe(log):
    check(r.single(log,"shape")==dict(tokens="64",rows="96",seed="8317"),"probe inputs")
    rows=fields(log,"probe")
    check([(int(x["width"]),int(x["pass"]),x["mode"]) for x in rows]==[
          (width,i//2+1,name) for width in (896,4864)
          for i,name in enumerate(("single","twin","twin","single"))] and
          all(x["equal"]=="6144" and D(x["seconds"])>0 for x in rows),"probe results")
    return rows


def signature(log,dot):
    check(r.single(log,"paired")=={"rows":"2","lanes":"4","packed":"word"}
          and r.single(log,"dot")=={"single":dot},"paired kernel or scalar path")


def offline(folder,binaries=None):
    meta=hashes(folder/"build.txt")
    with TemporaryDirectory() as td:
        src=Path(td)/"src"
        stage.stage(src)
        for file in stage.BASE:
            check(meta[file]==digest(src/file),"source "+file)
    check(tuple(meta["/in/model.a7q4c"+s] for s in ("",".sums"))==MODEL and
          meta["/in/prompt.txt"]==digest(STORY) and meta["/in/cut.ids"]==digest(g.CUT/"cut.ids")
          and meta["/src-inject.py"]==digest(g.HERE/"inject.py"),"test inputs")
    check(meta[g.PROGRAM]+"  twin" in (HERE/"twin.sh").read_text(),"board identity")
    check((folder/"faults.txt").read_bytes()==(w.DATA/"raw/validation/faults.txt").read_bytes(),"corrupt copy")
    if binaries:
        for file in ("check","count","a7-qwen-onepass"):
            check(meta["/out/bin/"+file]==digest(binaries/file),"different binary")
    stats=instructions(folder,binaries/"count" if binaries else None)
    for platform in ("qemu","sanitize"):
        probe((folder/(platform+"-probe.txt")).read_text())
        ref=r.REFERENCE if platform=="qemu" else control(
              (ROOT/"results/20261230-l1/raw/validation/sanitize-story-original.txt").read_text())
        for name in ("story","integrated","story-fault"):
            fault=name.endswith("fault")
            if fault and platform!="qemu":
                continue
            mode,dot=("stock","byte") if name=="story" else ("direct","word")
            model="--sums model.a7q4c.sums --fallback model.a7q4c /tmp/faulty" if fault else "model.a7q4c"
            raw=(folder/(platform+"-"+name+".txt")).read_text()
            cmd=f"args --profile --new 2 --dot {dot} --reader {mode} {model} "+' '.join(STORY.read_text().split())
            check(raw.splitlines()[0]==cmd and raw.endswith("exit rc=0\n"),"story input")
            signature(raw,dot)
            g.validate(raw,mode,ref,64,2,offline=True,damaged=fault)
    w.check_readers(folder,CHECKS)
    signature((folder/"qemu-cut.txt").read_text(),"word")
    return meta[g.PROGRAM],dict(shape.tables(folder),**{"instructions.csv":as_csv(stats)})


def captured(folder,label,sha):
    archive,files=r.check_archive(label,folder)
    name=label+"-twin.txt"
    text=(folder/name).read_text()
    console=folder/(label+".console")
    sd=folder/(label+".sd")
    expected={"twin":sha,"twin.sh":digest(HERE/"twin.sh"),name:digest(folder/name)}
    if label=="combined":
        expected["prompt.txt"]=digest(STORY)
    case=r.single(text,"case")
    start,=re.findall(r"^start twin (\d+)$",console.read_text(),re.M)
    check(files==[name] and sd.read_text().splitlines()[0]=="archive="+archive and
          hashes(console)==hashes(sd)==expected and console.read_text().splitlines()[-1]=="twin complete "+label,
          "input, card, console or backup")
    check(case["program"]=="twin" and case["swappiness"]=="60" and case["readahead_kib"]=="128" and
          int(start)<=int(case["epoch"])<=int(start)+2 and
          re.search(r"\nexit rc=0 epoch=\d+\n\Z",text),"launch or exit")
    return text


def savings(rows,model):
    times={(x["pass"],int(x["width"]),x["mode"]):D(x["seconds"]) for x in rows}
    pred=[]
    for order in ("1","2"):
        before=after=D(0)
        for t in model:
            if int(t["prompt"])!=64:
                continue
            n=int(t["rows"])
            width=int(t["width"])
            before+=times[order,width,"single"]*n
            after+=times[order,width,"twin"]*(n+int(t["singleton_tiles"]))
        check(before>0 and after>0,"no timed groups")
        pred.append(dict(order=order,single_s=f"{before/96:.6f}",twin_s=f"{after/96:.6f}",
                         predicted_saving_s=f"{(before-after)/96:.6f}",
                         reduction_pct=f"{100*(before-after)/before:.5f}",passed=int(after<before)))
    return pred


def selected(folder):
    prior=None if folder==DATA/"raw" else folder
    reader=w.reader_for(prior or g.DATA/"raw")
    word=prior or w.DATA/"raw"
    dot="byte"
    if (word/"word.sd").exists():
        sha=hashes(w.DATA/"raw/validation/build.txt")[g.PROGRAM]
        if w.board(word,sha,reader)["decision.txt"]=="word_decode_pass=1\n":
            dot="word"
    return reader,dot


def onboard(folder,sha,tables):
    micro=captured(folder,"micro",sha)
    check(micro.splitlines()[1]=="args --pair-probe","probe arguments")
    samples=probe(micro)
    pred=savings(samples,list(csv.DictReader(io.StringIO(tables["request-model.csv"]))))
    ok=all(x["passed"] for x in pred)
    tables.update({"micro.csv":as_csv(samples),"prediction.csv":as_csv(pred),"decision.txt":
                   "twin_probe_pass="+str(int(ok))+"\n"})
    if not (folder/"combined.sd").exists():
        return
    check(ok,"ineligible board run")
    text=captured(folder,"combined",sha)
    check(int(r.single(text,"case")["epoch"])>=int(r.single(micro,"exit")["epoch"]),"probe order")
    reader,dot=selected(folder)
    args=f"args --profile --new 2 --reader {reader} --dot {dot} --cold --fallback "
    m="/mnt/sd/workspace/qwen-a7/qwen2.5.reference.a7q4"
    check(text.splitlines()[1]==args+m+" "+m+"c "+" ".join(STORY.read_text().split()),"chosen reader and dot")
    signature(text,dot)
    g.validate(text,reader,r.REFERENCE,64,2)
    run,phases,layers=r.profile(text,"combined-I","twin")
    bypass=sum(int(t["bypasses"]) for t in fields(text,"reader"))
    check(run["matrix_bytes"]==r.TOTAL["new"],"logical reads")
    result=dict(reader=reader,single=dot,bypasses=bypass,**run)
    delta=[]
    for name,est in zip(("early","late"),pred,strict=True):
        base_dir=LANES/"raw" if folder==DATA/"raw" else folder
        ref=(base_dir/(name+"-lanes.txt")).read_text()
        old=r.profile(ref,name+"-E","lanes")[0]
        check(control(ref)==r.REFERENCE and old["end_epoch"]<=run["start_epoch"],"comparison order")
        saved=old["body_s"]-run["body_s"]
        delta.append(dict(reference=old["run"],predicted_body_saving_s=est["predicted_saving_s"],
                          observed_body_saving_s=saved,residual_s=saved-D(est["predicted_saving_s"]),
                          first_saving_s=old["first_s"]-run["first_s"],
                          total_saving_s=old["total_s"]-run["total_s"]))
    tables.update({"request.csv":as_csv([result]),"phases.csv":as_csv(phases),"layers.csv":as_csv(layers),
                   "comparison.csv":as_csv(delta)})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group()
    m.add_argument("--session",type=Path)
    m.add_argument("--build",type=Path)
    m.add_argument("--preview",action="store_true")
    m.add_argument("--emit",action="store_true")
    m.add_argument("--seal",action="store_true")
    p.add_argument("--binaries",type=Path)
    opt=p.parse_args()
    raw=DATA/"raw"
    sha,tables=offline(opt.build or raw/"validation",opt.binaries)
    print("Checked RV32 and portable pairs, file recovery, 64 and 241 input requests.")
    if opt.build:
        print(tables["loop.csv"]+tables["instructions.csv"],end="")
        raise SystemExit
    folder=opt.session or raw
    if (folder/"micro.sd").exists():
        onboard(folder,sha,tables)
    if opt.preview or opt.session:
        for name in ("prediction.csv","decision.txt","request.csv","comparison.csv"):
            if name in tables:
                print(tables[name],end="")
        raise SystemExit
    if not (raw/"combined.sd").exists():
        check((DATA/"LIMITS.md").is_file(),"missing account of the board window")
    for name,text in tables.items():
        path=DATA/name
        if opt.emit and not path.exists():
            with path.open("x") as f:
                f.write(text)
        check(path.read_bytes()==text.encode(),"different summary "+name)
    # A later board group can still be running when the report first uses this table.
    if opt.emit and not (DATA / "SHA256SUMS").exists():
        print("Verified derived tables. Sealing is a separate step.")
        raise SystemExit
    paths={w.DATA/"SHA256SUMS"}
    for base in (DATA,HERE):
        paths.update(x for x in base.rglob("*") if x.is_file() and "__pycache__" not in x.parts
                     and x.name not in ("SHA256SUMS",".DS_Store"))
    manifest=DATA/"SHA256SUMS"
    content="".join(f"{digest(x)}  {x.relative_to(ROOT)}\n" for x in sorted(paths))
    if opt.seal:
        with manifest.open("x") as f:
            f.write(content)
    if not opt.emit or manifest.exists():
        check(manifest.read_bytes()==content.encode(),"twin proof")
    print("Verified row-pair decisions, measurements and receipts.")
