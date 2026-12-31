#!/usr/bin/env python3
"""Validate the aligned decode experiment from the producer's ranges to the last output."""
from argparse import ArgumentParser
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys

import materialize
import estimate
import forecast
import extents
from inject import locations

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/"results/20261230-sector"
sys.path.insert(0,str(HERE.parent/"onboard"))
import review as r
from replay import MODEL, account, check, control, digest, fields, onepass
from stage import hashes
from bounds import as_csv

OLD=ROOT/"results/20261226/board/sustain-d1-seq2.txt"
LINUX=ROOT/"results/onepass/portable/x86_64/short-b6.txt"
CUT=ROOT/"results/20261230-handoff/raw/rv32"
PROGRAM="/out/bin/a7-qwen-onepass"
ORDER=("s1","f1","d1","d2","f2","s2")
MODES={"s":"stock","f":"framed","d":"direct"}


def reference(platform):
    prompt=LINUX if platform in ("sanitize","tsan") else OLD
    text=prompt.read_text()
    check(re.search(r"^args .* 12522 5193$",text,re.M),"reference IDs")
    words,sums=control(text)
    check(len(words)==len(sums)==16 and [w.split()[1] for w in words[:4]]==["264","882","11","279"],
          "historical comparison")
    return words[:4],sums[:4]


def validate(raw,mode,ref,n=2,out=4,offline=False,damaged=False):
    onepass(raw,n,out)
    check(r.single(raw,"done")["generated"]==str(out) and control(raw)==ref,"incorrect outputs")
    check(r.single(raw,"exit")["rc"]=="0" and not re.search(
        r"runtime error:|Sanitizer|SUMMARY:|unverified weight|WARNING:",raw),"execution")
    plan,steps=account(n,out)
    transfers=fields(raw,"reader")
    phases=fields(raw,"prefill")+fields(raw,"decode")
    check(len(transfers)==len(phases)==out and sum(int(t["input"]) for t in phases)==n+out-1,
          "phase count or width")
    for t,seen,p in zip(steps,transfers,phases,strict=True):
        expected=estimate.shape(plan,t,mode)
        check(all(seen[k]==v for k,v in expected.items()) and p["pos"]==expected["pos"],
              f"read coverage {mode} at {p['pos']}")
        check(D(seen["worker_cpu_s"])>=0 or D(seen["worker_cpu_s"])==-1,"thread clock")
        check(int(seen["bypasses"])>=0 and (not offline or seen["bypasses"]=="0"),"host fallback")
        if offline:
            check(int(p["retries"])==(8 if damaged else 0) and int(p["fallback_rows"])==(4 if damaged else 0),
                  "offline retry count")
    rows=fields(raw,"retry_row")
    if damaged:
        expect=[off for _,off,_ in locations()]*out
        check([int(e["canonical"]) for e in rows]==expect and
              all(e["canonical"]==e["physical"] and e["from"]=="read" for e in rows),"damaged row positions")
    elif offline:
        check(not rows,"unexpected offline recovery")
    check(sum(int(p["fallback_rows"]) for p in phases)<=len(rows)<=sum(int(p["retries"]) for p in phases),
          "recovery totals")


def offline(folder,bin_dir=None):
    b=hashes(folder/"build.txt")
    with TemporaryDirectory() as d:
        src=Path(d)/"src"
        materialize.stage(src)
        for file in materialize.BASE:
            check(b[file]==digest(src/file),"source "+file)
    check(tuple(b["/in/model.a7q4c"+s] for s in ("",".sums"))==MODEL and
          b["/in/cut.ids"]==digest(CUT/"cut.ids") and b["/src-inject.py"]==digest(HERE/"inject.py"),"test inputs")
    check(b[PROGRAM]+"  sector" in (HERE/"sector.sh").read_text(),"program not pinned")
    if bin_dir:
        for name in ("a7-qwen-onepass","check"):
            check(b["/out/bin/"+name]==digest(bin_dir/name),"different binary")
    flips="".join(f"flip offset={off} row_at={row} stride={stride}\n" for off,row,stride in locations())
    check((folder/"faults.txt").read_text()==flips+
          "damaged_sha256=49b7b5c06bb03ffdc00431d973559704e73adee9a8797b038dea37d78e9c09e3\n",
          "faulty input evidence")
    for platform in ("qemu","sanitize","tsan"):
        ref=reference(platform)
        names=["direct-fault"]
        if platform!="tsan":
            check((folder/(platform+"-check.txt")).read_text()==
                  "1024 bitwise dot comparisons passed, including zero and fallback scales\n"
                  "524800 layouts, 9216 complete matrix walks, max unused 11968 bytes\n","coverage checks")
            names+=["stock","framed","direct","framed-fault"]
        for name in names:
            mode=name.split("-")[0]
            fault=name.endswith("fault")
            model="--sums model.a7q4c.sums --fallback model.a7q4c /tmp/faulty" if fault else "model.a7q4c"
            log=(folder/(platform+"-"+name+".txt")).read_text()
            check(log.splitlines()[0]==f"args --profile --new 4 --reader {mode} {model} 12522 5193" and
                  log.endswith("exit rc=0\n"),"test command")
            validate(log,mode,ref,offline=True,damaged=fault)
    abort=(folder/"qemu-abort.txt").read_text()
    check("unverified weight row at offset 4165504\n" in abort and
          abort.endswith("stream: weight row still disagrees with its checksum after rereading\nexit rc=1\n")
          and not control(abort)[0] and not fields(abort,"done"),"no backup must stop")
    cut=(folder/"qemu-cut.txt").read_text()
    check(cut.splitlines()[0].split()==["args","--profile","--new","3","--reader","direct","model.a7q4c",
                                         *(CUT/"cut.ids").read_text().split()],"cut inputs")
    validate(cut,"direct",control((CUT/"b6.txt").read_text()),241,3,offline=True)
    return b[PROGRAM]


def summarize(raw,key):
    mode=MODES[key[0]]
    case=r.single(raw,"case")
    check(case["program"]=="sector" and case["key"]==key and case["reader"]==mode and
          case["swappiness"]=="60" and case["readahead_kib"]=="128","A7 settings")
    base="/mnt/sd/workspace/qwen-a7/qwen2.5.reference.a7q4"
    check(raw.splitlines()[1]==f"args --profile --new 4 --reader {mode} --cold --fallback {base} {base}c 12522 5193",
          "A7 input completeness")
    return measure(raw,key,mode)


def measure(raw,key,mode):
    """Matched 2/4 accounting shared by the reader and word-dot experiments."""
    case=r.single(raw,"case")
    validate(raw,mode,reference("qemu"))
    done=r.single(raw,"done")
    snap=fields(raw,"snapshot")
    check([(v["phase"],int(v["pos"])) for v in snap]==[("start",0),("ready",0),("prefill",0),
                        ("decode",2),("decode",3),("decode",4)],"A7 phase order")
    steps=fields(raw,"prefill")+fields(raw,"decode")
    rows=[]
    for p,transfer,t,a,z in zip(steps,fields(raw,"reader"),fields(raw,"traffic"),snap[1:-1],snap[2:],strict=True):
        check(p["pos"]==z["pos"]==t["pos"] and D(p["elapsed"])>0,"steps")
        rows.append(dict(key=key,mode=mode,phase=z["phase"],pos=z["pos"],elapsed_s=D(p["elapsed"]),
                     wait_s=D(p["wait_s"]),check_s=D(t["check_s"]),matvec_s=D(p["matvec_s"]),
                     read_s=D(p["read_s"]),worker_cpu_s=D(transfer["worker_cpu_s"]),
                     payload=int(t["read_bytes"]),issued=int(transfer["issued_bytes"]),
                     copied=int(transfer["bridge_bytes"]),calls=int(transfer["calls"]),
                     mmc_reads=r.delta(a,z,"mmc_reads"),mmc_sectors=r.delta(a,z,"mmc_sectors"),
                     mmc_written=r.delta(a,z,"mmc_written"),retries=int(p["retries"]),
                     fallback_rows=int(p["fallback_rows"]),advice_errors=int(t["advice_errors"]),
                     bypasses=int(transfer["bypasses"])))
    decode=rows[1:]
    def add(k):
        return sum(p[k] for p in decode)
    cpu=add("worker_cpu_s") if all(p["worker_cpu_s"]>=0 for p in decode) else -1
    start=int(case["epoch"])
    stop=int(r.single(raw,"exit")["epoch"])
    check(stop-start+1>=D(done["total_s"])>=D(done["first_token_s"])+add("elapsed_s")-D(".003"),"timeline")
    record=dict(key=key,mode=mode,start=start,stop=stop,first_s=done["first_token_s"],total_s=done["total_s"],
                decode_s=add("elapsed_s"),decode_worker_cpu_s=cpu,decode_wait_s=add("wait_s"),
                decode_check_s=add("check_s"),decode_matvec_s=add("matvec_s"),decode_read_s=add("read_s"),
                decode_mib=D(add("mmc_sectors"))/2048,decode_requests=add("mmc_reads"),
                decode_payload=add("payload"),decode_issued=add("issued"),
                decode_retries=add("retries"),decode_fallback_rows=add("fallback_rows"),
                request_retries=sum(p["retries"] for p in rows),request_fallback=sum(p["fallback_rows"] for p in rows),
                bypasses=add("bypasses"),advice_errors=add("advice_errors"),peak_rss_mib=done["peak_rss_mib"],
                **{k:r.delta(snap[0],snap[-1],k) for k in ("mmc_written","pswpin","pswpout","oom_kill")})
    return record,rows


def compare(records):
    changes=[]
    for turn in ("1","2"):
        for a,b in (("s","f"),("f","d"),("s","d")):
            x=records[a+turn]
            y=records[b+turn]
            for key in ("decode_s","decode_worker_cpu_s","decode_wait_s","decode_read_s",
                        "decode_mib","decode_requests","total_s"):
                old,new=D(x[key]),D(y[key])
                if old<=0 or new<0:
                    continue
                changes.append(dict(turn=turn,baseline=x["mode"],variant=y["mode"],metric=key,old=old,new=new,
                    saved=old-new,reduction_pct=f"{(old-new)*100/old:.5f}",ratio=f"{old/new:.5f}" if new else ""))
    eligible=all(records["d"+t]["decode_s"]<min(records[k+t]["decode_s"] for k in ("f","s")) and
                 not records["d"+t]["bypasses"] for t in ("1","2"))
    return changes, eligible


def board(folder,sha):
    archive,saved=r.check_archive("sector",folder)
    check(saved==["sector-"+k+".txt" for k in ORDER],"files")
    console=folder/"sector.console"
    receipt=folder/"sector.sd"
    log=console.read_text()
    ids={"sector":sha,"sector.sh":digest(HERE/"sector.sh"),**{name:digest(folder/name) for name in saved}}
    starts=re.findall(r"^start (\w+) (\d+)$",log,re.M)
    check(tuple(item[0] for item in starts)==ORDER and hashes(console)==hashes(receipt)==ids and
          receipt.read_text().splitlines()[0]=="archive="+archive and
          log.splitlines()[-1]=="sector complete sector","SD copy or reversal")
    records={}
    steps=[]
    stop=0
    for (key,epoch),name in zip(starts,saved,strict=True):
        raw=(folder/name).read_text()
        run,rows=summarize(raw,key)
        check(stop<=int(epoch)<=run["start"]<=int(epoch)+2,"process order")
        stop=run["stop"]
        records[key]=run
        steps.extend(rows)
    changes,eligible=compare(records)
    return {"runs.csv":as_csv(list(records.values())),"steps.csv":as_csv(steps),"paired.csv":as_csv(changes),
            **{n:as_csv(t) for n,t in extents.derive().items()},"device-delta.csv":as_csv(extents.observed(steps)),
            "planned.csv":estimate.example(),"schedule.csv":as_csv(forecast.schedule()),
            "forecast.csv":as_csv(forecast.projected()),"prediction-error.csv":as_csv(forecast.compare(records)),
            "decision.txt":"direct_decode_pass="+str(int(eligible))+"\n"}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--build",type=Path)
    mode.add_argument("--session",type=Path)
    mode.add_argument("--preview",action="store_true")
    mode.add_argument("--emit",action="store_true")
    mode.add_argument("--seal",action="store_true")
    cli.add_argument("--binaries",type=Path)
    opt=cli.parse_args()
    raw=DATA/"raw"
    sha=offline(opt.build or raw/"validation",opt.binaries)
    print("Validated all readers, cut, two sides of split rows, missing backup and thread safety logs.")
    if opt.build:
        raise SystemExit
    tables=board(opt.session or raw,sha)
    if opt.preview or opt.session:
        print(tables["runs.csv"]+tables["prediction-error.csv"]+tables["device-delta.csv"]+tables["decision.txt"],end="")
        raise SystemExit
    for name,body in tables.items():
        dest=DATA/name
        if opt.emit and not dest.exists():
            with dest.open("x") as f:
                f.write(body)
        check(dest.read_bytes()==body.encode(),"unexpected "+name)
    sums=DATA/"SHA256SUMS"
    # A later board group can still be running when the report first uses this table.
    if opt.emit and not (DATA / "SHA256SUMS").exists():
        print("Verified derived tables. Sealing is a separate step.")
        raise SystemExit
    paths={ROOT/"results/20261230-sd/SHA256SUMS"}
    for base in (DATA,HERE):
        paths.update(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.name not in (".DS_Store","SHA256SUMS"))
    body="".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    if opt.seal:
        with sums.open("x") as f:
            f.write(body)
    if not opt.emit or sums.exists():
        check(sums.read_text()==body,"sector archive")
    print("Matched sector runs, release binaries and recovery results verified.")
