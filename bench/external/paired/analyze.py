#!/usr/bin/env python3
"""Check matched output, executables, charged reads and time in an ARM64 Linux guest."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import csv
import re
import shlex
from measure import args, orders


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fields(file):
    return dict(line.split("=",1) for line in file.read_text().splitlines())


def hashes(file):
    return {f:d for d,f in re.findall(r"^([0-9a-f]{64})  (\S+)$",file.read_text(),re.M)}


def table(path, rows):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(folder,label,mode,count=3):
    meta = fields(folder/(label+".meta"))
    require(meta["mode"]==mode and meta["rc"]==meta["oom_kill"]=="0" and
            meta["resident_pages"]=="0,0,0" and shlex.split(meta["command"])==args(mode,count),label)
    stdout = (folder/(label+".stdout")).read_text()
    log = (folder/(label+".stderr")).read_text()
    if mode.startswith("B"):
        ids = re.findall(r"^TOKEN (\d+) ",stdout,re.M)
        require(len(ids)==count and ids[:3]==["264","882","11"] and
                f"done generated={count} " in log and f"plan policy={mode} fill=eager cold=1" in log,
                f"{label}: A7 output")
        require(not re.search(r"(advice_errors|retries|fallback_rows)=[1-9]",log),f"{label}: I/O")
        values = [float(t) for t in re.findall(r"^decode .*?elapsed=([\d.]+)",log,re.M)]
        require(len(values)==count-1 and log.count(" logits=")==count,f"{label}: decode count")
        require(re.findall(r" logits=([0-9a-f]+)",log)[:3]==
                ["aa924581a8eecdee","c552ec96c55fdeeb","2d7ea7f3927dfe2e"],label+" logits")
        decode = sum(values)*1000/(count-1)
        observed = max(int(s) for s in re.findall(r" VmHWM=(\d+)",log))/1024
    else:
        require("12522 -> 'Once'" in log and "5193 -> ' upon'" in log and
                f"n_predict = {count}," in log and stdout.rstrip("\n").startswith(" a time,"),label+" prompt")
        if count==3:
            require(stdout.rstrip("\n")==" a time,",label+" text")
        if mode=="llama":
            require("[FlexInfer]" not in log,label+" unexpected mode")
        else:
            active = int(mode=="prefetch")
            require(re.search(rf"prefetch threads={active}, streaming tensors=\d+, release_after_use=true",log),
                    label+" streaming")
        timing = re.findall(r": +eval time = +([\d.]+) ms / +(\d+) runs",log)
        require(len(timing)==1 and int(timing[0][1])==count-1,label+" decode count")
        decode = float(timing[0][0])/(count-1)
        observed = ""
    return dict(limit_mib=int(folder.name),mode=mode,run=label,wall_ms=int(meta["wall_ns"])/1e6,
                decode_ms=round(decode,4),maxrss_mib=int(meta["maxrss_kib"])/1024,
                input_mib=int(meta["inblock"])/2048,user_ms=round(float(meta["user_s"])*1000,4),
                sys_ms=round(float(meta["system_s"])*1000,4),major=int(meta["major"]),
                limit_events=int(meta["limit_events"]),snapshot_hwm_mib=observed)


def block(root, raw):
    flex = root/"flexinfer"/"raw"
    original = hashes(flex/"cmake.txt")
    modified = hashes(flex/"cmake-qwen846.txt")
    weights = list(hashes(root/"host"/"inputs.sha256").values())
    results = []
    binary = None
    records = (raw/"runner.txt").read_text().splitlines()
    runs = iter(records)
    require(len(records)==74, "console length")
    for cap in (128,512):
        directory = raw/str(cap)
        env = fields(directory/"environment.txt")
        require(env["memory.max"]==str(cap*2**20) and env["memory.swap.max"]=="0" and
                env["affinity"]=="[0, 1]" and env["kernel"].endswith(" aarch64"),"limits")
        require(env["model.a7q4c"]==weights[1] and env["model.a7q4c.sums"]==weights[2] and
                env["model.gguf"]==hashes(flex/"quantize.txt")["qwen-q4_0.gguf"],"model hashes")
        build = hashes(directory/"build.txt")
        if binary is None:
            binary = build["/tmp/bin/a7-qwen"]
        require(binary==build["/tmp/bin/a7-qwen"] and
                original["llama-cli"]==modified["llama-cli"]==build["/work/bin/llama-cli"] and
                modified["flexinfer-cli"]==build["/work/bin-qwen846/flexinfer-cli"],"executables")
        plan = orders(cap)
        require(env["order"]==" ".join(",".join(row) for row in plan),"order")
        require(len({pair for row in plan for pair in zip(row,row[1:])})==30,"adjacency")
        require(all(len(set(col))==6 for col in zip(*plan)),"not position balanced")
        require(len(list(directory.glob("*.meta")))==(36 if cap==128 else 38),"unexpected runs")
        for i,row in enumerate(plan,1):
            for mode in row:
                item = run(directory,f"r{i:02d}-{mode}",mode)
                check_console(next(runs),item)
                if mode.startswith("B"):
                    tokens = (directory/(item["run"]+".stdout")).read_text().splitlines()
                    expected = [s for s in (root/"host"/"legacy.txt").read_text().splitlines()
                                if s.startswith("TOKEN ")]
                    require(tokens==expected,"top-five mismatch")
                results.append(dict(block=raw.name,**item))
    for mode in ["B3","llama"]:
        check_console(next(runs),run(raw/"512","long-"+mode,mode,16))
    require((raw/"512"/"long-llama.stdout").read_bytes()==
            (flex/"qwen-652"/"r01-mmap.stdout").read_bytes(),"long GGUF text")
    require((raw/"512"/"long-B3.stdout").read_text().splitlines()[3].startswith("TOKEN 279 "),"long A7 text")
    return binary,results


def check_console(line,item):
    cap,label,rc,ms,rss,reads = line.split()
    require(int(cap)==item["limit_mib"] and label==item["run"] and rc=="0" and
            float(ms)==round(item["wall_ms"],2) and float(rss)==item["maxrss_mib"] and
            float(reads)==item["input_mib"], "console vs wait4")


def summarize(rows,name):
    for cap,mode in sorted({(r["limit_mib"],r["mode"]) for r in rows}):
        group = [r for r in rows if r["limit_mib"]==cap and r["mode"]==mode]
        summary = dict(block=name,limit_mib=cap,mode=mode,n=len(group))
        for stat in list(group[0])[4:]:
            data = [r[stat] for r in group if r[stat]!=""]
            summary[stat] = round(median(data),5) if data else ""
            if stat in {"decode_ms","wall_ms"}:
                summary[stat+"_min"] = min(data)
                summary[stat+"_max"] = max(data)
        summary["wall_below_llama"] = sum(r["wall_vs_llama"]<1.0 for r in group)
        yield summary


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,help="archive root containing flexinfer, host and paired/raw")
    p.add_argument("out",type=Path)
    p.add_argument("--blocks",type=int,default=3,choices=[1,2,3])
    opt = p.parse_args()
    raw = opt.results/"paired"/"raw"
    results, batches, binaries = [],[],set()
    for i in range(1,opt.blocks+1):
        folder = raw/f"b{i}"
        binary,rows = block(opt.results,folder)
        binaries.add(binary)
        for name in ("long-B3.stdout","long-llama.stdout"):
            require((folder/"512"/name).read_bytes()==(raw/"b1"/"512"/name).read_bytes(),name)
        ref = {(r["limit_mib"],r["run"][:3]):r["wall_ms"] for r in rows if r["mode"]=="llama"}
        for r in rows:
            r["wall_vs_llama"] = r["wall_ms"]/ref[(r["limit_mib"],r["run"][:3])]
        batches.extend(summarize(rows,folder.name))
        results.extend(rows)
    require(len(binaries)==1,"inconsistent native binaries")
    require(len({(raw/f"b{i}"/"runner.txt").read_bytes() for i in range(1,opt.blocks+1)})==opt.blocks,
            "duplicate console")
    with (raw.parent/"tokens.csv").open() as f:
        tokens = list(csv.DictReader(f))
    first = raw/"b1"/"512"
    require(len(tokens)==16 and [t["compact_id"] for t in tokens]==
            re.findall(r"^TOKEN (\d+) ",(first/"long-B3.stdout").read_text(),re.M),"compact IDs")
    require("".join(t["gguf_text"] for t in tokens)==(first/"long-llama.stdout").read_text().rstrip("\n"),
            "GGUF text")
    require([t["compact_id"] for t in tokens[:3]]==[t["gguf_reencoded_id"] for t in tokens[:3]] and
            tokens[3]["compact_id"]=="279" and tokens[3]["gguf_reencoded_id"]=="1052","common prefix")
    medians = list(summarize(results,"all"))
    for s in medians:
        print(s["limit_mib"],s["mode"],*[round(s[k],2) for k in
              ["wall_ms","decode_ms","maxrss_mib","input_mib","wall_vs_llama"]])
    opt.out.mkdir(exist_ok=True,parents=True)
    table(opt.out/"runs.csv",results)
    table(opt.out/"blocks.csv",batches)
    table(opt.out/"medians.csv",medians)
    print(f"Verified {len(results)} equal-output Qwen runs and {2*opt.blocks} longer-output diagnostics")


if __name__=="__main__":
    main()
