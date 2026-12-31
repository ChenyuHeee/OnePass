#!/usr/bin/env python3
"""Validate the two A7 runs before comparing time and MMC sectors. No serial access."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import os
import sys

import bounds
from replay import ROOT, RESULTS, STORY, check, control, digest, fields, onepass
from stage import DATA, hashes

OLD=RESULTS/"deep-reference/ref-h1-deep6.txt"
SCRIPT=ROOT/"onepass/board.sh"
FOLDER="/mnt/sd/workspace/qwen-a7"
MODEL=FOLDER+"/qwen2.5.reference.a7q4c"
COMMON=["--profile","--new","2","--cold","--fallback",MODEL[:-1],MODEL,*STORY.read_text().split()]
B6="--ctx 1024 --policy B6 --fill first --batch 8 --pool-kib 65536 --cache-mib 64 --tile-kib 512 --budget-mib 80".split()
ARGS={"b6":" ".join(B6+COMMON),"new":" ".join(COMMON)}


def preview():
    for order,names in [("ab",["b6","new"]),("ba",["new","b6"])]:
        lines=subprocess.check_output(["sh",SCRIPT,"pair",order,"preview"],text=True,
                                      env={**os.environ,"A7_MODEL_DIR":FOLDER}).splitlines()
        check(lines==[k+" "+ARGS[k] for k in names],"unexpected program or args for "+order)
    return {"b6":hashes(RESULTS/"deep-reference/inputs.sha256")["/in/runner"],
            "new":hashes(DATA/"rv32/build.txt")["/out/bin/a7-qwen-onepass"],
            "board.sh":digest(SCRIPT)}


def read_log(file,program):
    raw=file.read_text()
    check(raw.splitlines()[1]=="args "+ARGS[program] and
          re.search(r"\nexit rc=0 epoch=[0-9]+\n\Z",raw),"incomplete or altered command")
    case=fields(raw,"case")[0]
    check(case["program"]==program and control(raw)==control(OLD.read_text()),"reference outputs")
    done=fields(raw,"done")
    check(len(done)==1 and done[0]["generated"]=="2","completion")
    if program=="new":
        onepass(raw,64,2)
    else:
        plan=fields(raw,"plan")[0]
        check(plan["policy"]=="B6" and plan["fill"]=="first" and plan["preload_bytes"]=="0" and plan["cold"]=="1"
              and plan["pool_bytes"]=="67108864","B6 contract")
    steps=fields(raw,"prefill")+fields(raw,"decode")
    traffic=fields(raw,"traffic")
    reference=(DATA/"portable/x86_64"/("story-b6.txt" if program=="b6" else
                                      "story-a7-qwen-onepass.txt")).read_text()
    for tag,keys in (("prefill",("pos","input")),("decode",("pos","input")),
                     ("traffic",("pos","read_bytes","hit_bytes","kv_used"))):
        def counters(source):
            return [[r[k] for k in keys] for r in fields(source,tag)]
        check(counters(raw)==counters(reference),tag+" counters")
    snap=fields(raw,"snapshot")
    check(snap[0]["phase"]=="start" and snap[-1]["phase"]=="decode" and snap[-1]["pos"]=="64"
          and len(snap)==2+len(traffic),"device snapshots")
    check(all("mmc_sectors" in s for s in (snap[0],snap[-1])),"missing device sectors")
    sectors=int(snap[-1]["mmc_sectors"])-int(snap[0]["mmc_sectors"])
    check(sectors>=0,"MMC counter reset")
    return dict(engine=program,first_s=done[0]["first_token_s"],total_s=done[0]["total_s"],
                decode_s=steps[-1]["elapsed"],peak_rss_mib=done[0]["peak_rss_mib"],
                matrix_bytes=sum(int(t["read_bytes"]) for t in traffic),
                mmc_mib=sectors/2048,wait_s=round(sum(float(s["wait_s"]) for s in steps),3),
                matvec_s=round(sum(float(s["matvec_s"]) for s in steps),3),
                retries=sum(int(s["retries"]) for s in steps),
                fallback_rows=sum(int(s["fallback_rows"]) for s in steps),
                swappiness=case["swappiness"],readahead_kib=case["readahead_kib"])


def verify(folder,label):
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*",label),"label")
    log=folder/(label+".console")
    if log.exists():
        check((folder/(label+".rc")).read_text().strip()=="0","driver result")
        ids=hashes(log)
        order=re.findall(r"^start (b6|new) [0-9]+$",log.read_text(),re.M)
        check(sorted(order)==["b6","new"] and f"pair complete {label} " in log.read_text(),"order")
    else:
        # The SD directory has one terminal log per process and the binary identities.
        ids=hashes(folder/"inputs.sha256")
        order=sorted(ARGS,key=lambda k:int(fields((folder/f"{label}-{k}.txt").read_text(),"case")[0]["epoch"]))
    check(all(ids.get(k)==h for k,h in preview().items()),"binary or command script mismatch")
    records=[]
    for program in order:
        raw=folder/f"{label}-{program}.txt"
        if log.exists():
            check(digest(raw)==ids[raw.name],"retrieved bytes "+raw.name)
        records.append(read_log(raw,program))
    check(all(records[0][k]==records[1][k] for k in ("swappiness","readahead_kib")),"different system settings")
    return bounds.as_csv(records)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path,nargs="?")
    cli.add_argument("--label",default="pair")
    a=cli.parse_args()
    if a.directory is None:
        for name,h in preview().items():
            print(h,"",name)
        print("Dry run only. Both launch orders match the archived 64 input IDs.")
    else:
        sys.stdout.write(verify(a.directory,a.label))
