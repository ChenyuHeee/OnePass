#!/usr/bin/env python3
"""Check fixed read order, actual file geometry and device counts. Never rank simulator timings."""
from argparse import ArgumentParser
from decimal import Decimal as D
from pathlib import Path
import json
import re
import sys

import hardware
import phy
import geometry
import counters
import slot_recovery

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = hardware.DATA
sys.path.insert(0, str(HERE.parent/"onboard"))
import review as r
from bounds import as_csv
from replay import MODEL, check, digest, fields
from stage import hashes

ORDER = [(1,"stock"), (1,"aligned"), (1,"direct"), (2,"direct"), (2,"aligned"), (2,"stock")]
PAYLOAD = 33546240


def inspect(raw, a7):
    check(r.single(raw,"window")=={"offset":"201768960","rows":"66560","stride":"504",
                                  "bytes":str(PAYLOAD)}, "different weight range")
    files=fields(raw,"file")
    maps=fields(raw,"map")
    check([(v["name"],int(v["bytes"])) for v in files]==[("compact",278344704),("checks",3649504)]
          and [v["name"] for v in maps]==["compact","checks"], "files")
    for f,m in zip(files,maps,strict=True):
        check(m["state"] in ("unavailable","inconsistent","ok"),"mapping state")
        if m["state"]=="ok":
            unit=int(f["statfs_unit"])
            check((int(f["bytes"])+unit-1)//unit==int(m["clusters"]) and
                  1<=int(m["contiguous_runs"])<=int(m["clusters"]) and
                  int(m["longest_clusters"])*int(m["contiguous_runs"])>=int(m["clusters"]) and
                  int(m["first_mod_64k"])<65536 and not unit%int(m["block"]),"file layout")
    reads=fields(raw,"io")
    check([(int(t["pass"]),t["design"]) for t in reads]==ORDER,"read order")
    if a7:
        queue={t["key"]:int(t["value"]) for t in fields(raw,"queue")}
        check(queue.get("logical_block_size")==512 and queue.get("read_ahead_kb")==128 and
              0<queue["max_sectors_kb"]<=queue["max_hw_sectors_kb"]<=64,"queue")
    summary=[]
    for t in reads:
        if t["state"]!="ok":
            check(t["state"] in ("open_error","read_error","mismatch"),"failure state")
            check((t["state"]=="mismatch" and int(t["bad_rows"])>0) or
                  (t["state"]!="mismatch" and int(t["errno"])>0),"failure detail")
            if not a7:
                check(t["design"]=="direct" and t["state"]!="mismatch","host validation")
            continue
        rows=1040 if t["design"]=="stock" else 1024
        check(int(t["rows_per_call"])==rows and int(t["calls"])*rows==66560
              and int(t["payload"])==PAYLOAD and t["bad_rows"]==t["errno"]=="0" and
              D(t["read_s"])>0 and D(t["verify_s"])>0 and D(t["cpu_s"])>=0,"read evidence")
        if not a7:
            continue
        requests=int(t["mmc_reads"])
        sectors=int(t["mmc_sectors"])
        check(requests>0 and sectors>0 and sectors*512<=requests*queue["max_sectors_kb"]*1024,
              "device transfer size")
        rate=D(PAYLOAD)/D(t["read_s"])
        # A ratio to the raw pin ceiling is indicative only. Media can prefetch
        # during verification, and fadvise is a hint. Device deltas are system wide.
        summary.append(dict(turn=t["pass"],design=t["design"],bytes=PAYLOAD,calls=t["calls"],
                            read_s=t["read_s"], cpu_s=t["cpu_s"],verify_s=t["verify_s"],
                            payload_mib_s=f"{rate/(1<<20):.5f}",
                            payload_to_raw_pct=f"{rate*100/hardware.design()['raw_bytes_per_s']:.3f}",
                            mmc_reads=requests,mmc_sectors=sectors,mmc_ms=t["mmc_ms"],
                            extra_bytes=sectors*512-PAYLOAD,mean_request_kib=f"{D(sectors)/(2*requests):.4f}",
                            mmc_written=t["mmc_written"],advice_errors=t["advice_errors"]))
    return reads,summary


def offline(folder,binaries=None):
    b=hashes(folder/"build.txt")
    for source in [ROOT/"model.h",ROOT/"weights-check.h",HERE/"path.c"]:
        check(digest(source)==b[source.name],source.name)
    check(tuple(b["/in/model.a7q4c"+s] for s in ("",".sums"))==MODEL,"inputs")
    sha=b["/out/bin/path"]
    check(sha+"  path" in (HERE/"storage.sh").read_text(),"probe digest")
    if binaries:
        check(sha==digest(binaries/"path"),"binary mismatch")
    for name in ("qemu","sanitize"):
        raw=(folder/(name+".txt")).read_text()
        check(not re.search(r"runtime error:|Sanitizer|SUMMARY:|storage error",raw),"host errors")
        inspect(raw,False)
    hardware.check(json.loads((DATA/"raw/design.txt").read_text()))
    phy.check_files()
    return sha


def select(legs):
    """Pareto gate both directions against the original reader before integrating any shortcut."""
    bykey={(t["turn"], t["design"]):t for t in legs}
    def valid(t):
        return t and t["advice_errors"]=="0" and t["mmc_written"]=="0" and t["extra_bytes"]>=0
    eligible=[]
    for candidate in ("aligned","direct"):
        wins=True
        for side in ("1","2"):
            a,b=(bykey.get((side,name)) for name in ("stock",candidate))
            if not valid(a) or not valid(b) or any(D(a[k])<D(b[k]) for k in ("read_s","cpu_s")) or \
                    all(D(a[k])==D(b[k]) for k in ("read_s","cpu_s")):
                wins=False
        if wins:
            eligible.append(candidate)
    # On one core a read thread and an inference thread compete for CPU.
    # Among passing designs choose the lowest sum of charged CPU seconds.
    if eligible:
        return min(eligible,key=lambda c:sum(D(bykey[(side,c)]["cpu_s"]) for side in ("1","2")))
    return "stock"


def board(folder,sha):
    name, saved=r.check_archive("storage",folder)
    console=folder/"storage.console"
    receipt=folder/"storage.sd"
    ids={"path":sha,"storage.sh":digest(HERE/"storage.sh"),saved[0]:digest(folder/saved[0])}
    check(hashes(console)==hashes(receipt)==ids and receipt.read_text().splitlines()[0]=="archive="+name
          and console.read_text().splitlines()[-1]=="storage complete storage","SD receipt")
    raw=(folder/saved[0]).read_text()
    case=r.single(raw,"case")
    check(case["program"]=="path" and r.single(raw,"exit")["rc"]=="0" and
          int(r.single(raw,"exit")["epoch"])>int(case["epoch"]),"launch")
    runs,stats=inspect(raw,True)
    check(stats,"no clean observations")
    return {**geometry.summary(), "read.csv":as_csv(stats),
            "eligible.txt":"candidate="+select(stats)+"\n"+"".join(
                f"{v['pass']} {v['design']} {v['state']}\n" for v in runs)}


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
    print("File range, model checksum index, hardware constants and RV32 verification passed.")
    if opt.build:
        raise SystemExit
    tables=board(opt.session or raw,sha)
    if opt.preview or opt.session:
        for key in ("read.csv", "eligible.txt"):
            print(tables[key],end="")
        raise SystemExit
    tables["phases.csv"]=counters.summary()
    tables["recovery.csv"]=slot_recovery.summary([r.RECORD/"raw"/(k+"-b6.txt") for k in ("pair","reverse")])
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
    paths={r.RECORD/"SHA256SUMS", ROOT/"results/20261230-row/SHA256SUMS"}
    for base in (DATA,HERE):
        paths.update(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.name not in (".DS_Store","SHA256SUMS"))
    body="".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    if opt.seal:
        with sums.open("x") as f:
            f.write(body)
    if not opt.emit or sums.exists():
        check(sums.read_text()==body,"SD checksums")
    print("SD transfer evidence and board backup matched.")
