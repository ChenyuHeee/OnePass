#!/usr/bin/env python3
"""Reconcile platform-local inference math, separating tokens, printed candidates and FP32 checks."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import re
import struct

from analyze import CONTINUATION, SUSTAIN, extract, one, require, write_table
from host import digest,signature


def files(path):
    return {f:d for d,f in re.findall(r"^([0-9a-f]{64})  (\S+)$",path.read_text(),re.M)}


def check_trace(root,path):
    """Verify a separate, little-endian RV32 capture using the two replay logs."""
    folder = root/"math"
    event = struct.Struct("<4I")
    expected = [int(r["calls"]) for r in extract((folder/"rv32.txt").read_text(),"function")]
    require(len(expected)==5 and path.stat().st_size==event.size*sum(expected),"trace length")
    checksum = digest(path)
    for name in ("build.txt","darwin-build.txt"):
        require(checksum==files(folder/name)["calls.bin"],"trace digest")
    counts = [0]*len(expected)
    with path.open("rb") as trace:
        for block in iter(lambda:trace.read(event.size*4096),b""):
            for op,_,b,_ in event.iter_unpack(block):
                require(op<len(counts) and (op==0 or b==0),"trace operation or second input")
                counts[op] += 1
        require(counts==expected,"trace operation counts")
        matched = 0
        for platform in ("linux","darwin"):
            with (folder/(platform+".csv")).open() as f:
                for row in csv.DictReader(f):
                    call = int(row["call"])
                    require(1<=call<=sum(expected),"trace call number")
                    trace.seek(event.size*(call-1))
                    op,a,_,result = event.unpack(trace.read(event.size))
                    require((op,a,result)==(int(row["op"]),int(row["input"],16),int(row["rv32"],16)),
                            f"{platform} call {call} differs from trace")
                    matched += 1
    print(f"RV32 trace: verified {sum(counts)} calls and {matched} recorded platform differences")


def checked(folder,name):
    path = folder/(name+".txt")
    require(digest(path)==files(folder/"outputs.sha256")["/results/"+path.name],f"transcript {name}")
    log = path.read_text()
    require(one(log,"exit")["rc"]=="0" and one(log,"done"),f"exit {name}")
    return signature(log)


def arithmetic(root,platforms,out):
    folder = root/"math"
    linux,mac = [files(folder/p) for p in ["build.txt","darwin-build.txt"]]
    require(all(linux[k]==mac[k] for k in ["probe.c","calls.bin"]),"math trace")
    ops = ["powf","sqrtf","cosf","sinf","expf"]
    record = (folder/"rv32.txt").read_text()
    require(signature(record)==platforms["rv32"] and one(record,"exit")["rc"]=="0",
            "RV32 recording changed the result")
    expected = {r["name"]:int(r["calls"]) for r in extract(record,"function")}
    require(list(expected)==ops and sum(expected.values())==2037872, "call count")
    summary = []
    for platform,ref in (("linux","cc"),("darwin","mac")):
        control = (folder/(platform+"-native.txt")).read_text()
        require(signature(control)==platforms[ref] and one(control,"exit")["rc"]=="0",
                f"{platform} instrumentation changed output")
        log = (folder/(platform+"-replay.txt")).read_text()
        require(signature(log)==platforms["rv32"] and one(log,"exit")["rc"]=="0",
                f"{platform} replay vs RV32")
        require(one(log,"math_done")=={"calls":"2037872","recording":"0"},"incomplete replay")
        prev = 0
        counts = Counter()
        with (folder/(platform+".csv")).open() as f:
            for item in csv.DictReader(f):
                require(prev<int(item["call"])<=2037872,"call order")
                prev = int(item["call"])
                require(abs(int(item["native"],16)-int(item["rv32"],16))==1,"floating point distance")
                counts[int(item["pos"]),ops[int(item["op"])]] += 1
        functions = extract(log,"function")
        require([row["name"] for row in functions]==ops,"missing function")
        for row in functions:
            op = row["name"]
            require(int(row["calls"])==expected[op] and int(row["max_steps"])<=1,"function totals")
            require(sum(n for (pos,k),n in counts.items() if k==op)==int(row["differing"]),"difference log")
        for i,pos in enumerate([0,*range(2,17)]):
            summary.append(dict(platform=platform,step=i+1,pos=pos,**{op:counts[pos,op] for op in ops},
                native_match=int(platforms[ref][1][i]==platforms["rv32"][1][i]),replay_match=1))
    write_table(out/"math-differences.csv",summary)


def validate(root,out):
    oracle,control = root/"oracle",root/"reference"
    native = root/"sustained-host"
    host = root/"host"
    cross = files(root/"quality"/"raw"/"cross.txt")["/out/a7-qwen"]
    compiled = files(oracle/"environment.txt")
    require(compiled["a7-qwen"]==cross,"emulated ELF")
    require((control/"source.txt").read_text().splitlines()[0]=="191fd0aa79a81832962e036ddc456e89f28a8b23",
            "unmodified source")
    original = list(files(host/"inputs.sha256").values())
    for build in [compiled,files(control/"build.txt")]:
        require([build["model.a7q4c"],build["model.a7q4c.sums"]]==original[1:3],"oracle inputs")
    require(original==list(files(native/"inputs.sha256").values()),"Mac runner inputs")
    rv = checked(oracle,"seq1")
    require(rv==checked(oracle,"seq6first"),"RV32 policy comparison")
    require(rv[0]==checked(control,"old")[0],"old vs new RV32 top five")
    require(tuple(s[:3] for s in rv)==signature((host/"legacy.txt").read_text()),"short oracle")
    for sample,src in [("wide4","matched-host/wide4.txt"),("long4","host/long4.txt")]:
        require(checked(oracle,sample)==signature((root/src).read_text()),f"oracle {sample}")
    mac = signature((native/"seq3.txt").read_text())
    console = files(native/"host.console")
    for tag in sorted(SUSTAIN["sustain"][1]):
        path = native/(tag+".txt")
        require(digest(path)==console["host-d1-"+path.name], f"{tag} capture")
        log = path.read_text()
        require(signature(log)==mac and one(log,"exit")["rc"]=="0",f"native {tag}")
        require([int(t["evicted"]) for t in extract(log,"traffic")]==
                ([0]*11+[1]*5 if tag=="seq6first" else [0]*16),f"native eviction {tag}")
    platforms = {"rv32":rv,"mac":mac}
    for name in ("cc","clang-19"):
        regular = checked(control,name+"-b3")
        require(regular==checked(control,name+"-b6"),f"{name}: prefix vs elastic")
        platforms[name]=regular
    for i in range(1,4):
        path = root/f"paired/raw/b{i}/512"
        log = (path/"long-B3.stdout").read_text()+(path/"long-B3.stderr").read_text()
        require(signature(log)==platforms["cc"],"Linux countercheck")
    rows = []
    for name,(tokens,hashes) in platforms.items():
        require(len(tokens)==len(hashes)==16 and [int(t.split()[1]) for t in tokens]==CONTINUATION,
                f"{name}: output sequence")
        for i,(t,h) in enumerate(zip(tokens,hashes)):
            rows.append(dict(platform=name,step=i+1,token=t.split()[1],top_five=t.split(" top ")[1],
                             logits=h,rv32_top5_match=int(t==rv[0][i]),rv32_checksum_match=int(h==rv[1][i])))
    write_table(out/"numerics.csv",rows)
    arithmetic(root,platforms,out)
    print("16 matching greedy IDs on every platform, same-policy controls and original RV32 top five checked")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    validate(a.root,a.out or a.root)
