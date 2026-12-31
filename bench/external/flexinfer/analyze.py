#!/usr/bin/env python3
"""Check executable provenance, prompt, per-run modes, raw timing and paired syscall traces."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv
import hashlib
import json
import re
import shlex

# These names are directories under work/ or the published raw/ folder.
SPECS = (
    ("smol360", "smol360-trace192", ["smol360-low", "smol360-high"], [192, 512], "0.42450", 1030),
    ("smol", "smol-trace224", ["smol-low", "smol-high"], [224, 512], "0.44", 966),
    ("qwen", "qwen-trace652", ["qwen-652"], [512], "0.652", 846),
)
MODES = ("mmap","sync","prefetch")
MIB = 2**20


def require(test, msg):
    if not test:
        raise ValueError(msg)


def fields(path):
    return dict(line.split("=",1) for line in path.read_text().splitlines())


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def hashes(path):
    return {name: digest for digest, name in
            re.findall(r"^([0-9a-f]{64})  ([^\s]+)$", path.read_text(), re.M)}


def checked_lines(path):
    # strace -f can split a blocked syscall into two lines across thread IDs.
    pending = {}
    for raw in path.read_text().splitlines():
        pid, line = raw.split(maxsplit=1)
        if line.endswith("<unfinished ...>"):
            pending[pid] = line.split("<unfinished")[0].rstrip()
            continue
        if line.startswith("<... "):
            line = pending.pop(pid) + line.split(" resumed>",1)[1]
        yield pid, line
    require(not pending, f"{path}: incomplete trace")


def trace_info(folder, model, mode):
    path = folder/f"r01-{mode}.trace"
    readers = set()
    nr = nl = read = lock = 0
    direct = False
    largest = defaultdict(int)
    for pid,line in checked_lines(path):
        if line.startswith("openat(") and '"/tmp/model.gguf"' in line and "O_DIRECT" in line:
            direct = True
            require("= -1" not in line, "failed O_DIRECT open")
        if line.startswith("pread64("):
            m = re.search(r", (\d+), (\d+)\)\s+= (\d+)$",line)
            require(m, f"{path}: read error {line}")
            size, off, actual = map(int, m.groups())
            require(size==actual and not size%4096 and not off%4096, "short or unaligned read")
            readers.add(pid)
            nr += 1
            read += size
            largest[size,off] += 1
        if line.startswith("mlock("):
            m = re.search(r", (\d+)\)\s+= 0$",line)
            require(m, f"{path}: lock error {line}")
            nl += 1
            lock += int(m[1])
    if mode == "mmap":
        require(not direct and not read and not lock, "unexpected mmap behavior")
        largest_read = copies = 0
    else:
        require(direct and read and lock, "missing direct read or lock")
        require(len(readers) == (2 if mode=="prefetch" else 1), f"{path}: expected reader threads")
        largest_read, off = max(largest)
        copies = largest[largest_read,off]
        require(copies == 2, f"{path}: unexpected tied embedding reads")
    return dict(model=model,mode=mode,direct=int(direct),reader_tids=len(readers),
                pread_calls=nr,pread_bytes=read,mlock_calls=nl,mlock_requested_bytes=lock,
                largest_read_bytes=largest_read,largest_read_repeats=copies)


def parse(folder, label, mode, env, model, graph, traced):
    base = folder/label
    meta = fields(base.with_suffix(".meta"))
    report = base.with_suffix(".stderr").read_text()
    out = base.with_suffix(".stdout").read_bytes()
    count = int(env["tokens"])
    cmd = shlex.split(meta["command"])
    if traced:
        require(cmd[0] == "strace", "missing strace")
        cmd = cmd[cmd.index("-o")+2:]
    require(meta["mode"]==mode and int(meta["requested"])==count and meta["rc"]=="0", f"{base}: failed")
    require(meta["resident_pages_before"]=="0" and meta["oom_kill"]=="0" and meta["maxswap_kib"]=="0",
            f"{base}: guest cache, OOM or swap")
    require("--no-warmup" in cmd and "greedy" in report, f"{base}: decoding config")
    for flag,value in {"-p":"Once upon","-t":"1","-tb":"1","-n":str(count),"-s":"1","-b":"16",
                       "-ub":"16","--temp":"0","--repeat-penalty":"1","-c":"512"}.items():
        require(cmd[cmd.index(flag)+1]==value, f"{base}: wrong {flag}")
    for bad in ["failed to read tensor", "short read", "not enough space", "error loading model"]:
        require(bad not in report, f"{base}: {bad}")
    require(re.search(rf"graph nodes\s*= {graph}\b",report), f"{base}: graph")
    ids = re.findall(r"^\s*(\d+) -> '",report,re.M)
    require(ids == (["12522","5193"] if model=="qwen" else ["6403","1980"]), f"{base}: tokenization")
    if mode=="mmap":
        require("[FlexInfer]" not in report and "Using O_DIRECT" not in report, "mmap engine")
        require(any(x.endswith("/llama-cli") for x in cmd), "mmap command")
    else:
        threads = int(mode=="prefetch")
        path_mode = "threaded read" if threads else "synchronous read"
        require(f"weight loading mode={path_mode}" in report and "Using O_DIRECT" in report, "direct mode")
        require(re.search(rf"prefetch threads={threads}, streaming tensors=\d+, release_after_use=true",report),
                f"{base}: inactive streaming")
        require(cmd[cmd.index("-am")+1]==env["am"] and cmd[cmd.index("-tp")+1]==str(threads), "budget")
        if not traced:
            require(int(meta["maxlocked_kib"])>0, f"{base}: zero sampled VmLck")
    require(out.startswith(b" a time,"), f"{base}: empty or unexpected greedy output")
    def ms(pattern):
        found = re.findall(pattern, report)
        require(len(found)==1, f"{base}: missing timing {pattern}")
        return float(found[0])
    load = ms(r":\s+load time =\s+([\d.]+) ms")
    prompt = ms(r"prompt eval time =\s+([\d.]+) ms /\s+2 tokens")
    decode = ms(rf":\s+eval time =\s+([\d.]+) ms /\s+{count-1} runs")
    total = ms(r":\s+total time =\s+([\d.]+) ms")
    require(decode>0 and total>=decode, "invalid timings")
    row = dict(suite=folder.name,run=label,mode=mode,
               stdout_sha256=hashlib.sha256(out).hexdigest(),load_ms=load,prompt_ms=prompt,
               decode_ms=round(decode/(count-1),5),decode_tok_s=round(1000*(count-1)/decode,5),
               total_ms=total,wall_s=float(meta["wall_s"]),maxrss_mib=int(meta["maxrss_kib"])/1024,
               locked_mib=int(meta["maxlocked_kib"])/1024,read_mib=int(meta["inblock"])/2048,
               major_faults=int(meta["majflt"]),cgroup_max_events=int(meta["memory_events_max"]),
               user_s=float(meta["user_s"]),sys_s=float(meta["system_s"]))
    return row,out


def upstream(raw):
    folder = raw/"upstream"
    environment = (folder/"environment.txt").read_text()
    binaries = hashes(raw/"cmake.txt")
    for tool in ("flexinfer-bench", "llama-bench"):
        require(binaries[tool]+"  /work/bin/"+tool in environment, "wrong upstream benchmark")
    model = hashes(raw/"quantize-smol360.txt")["smol360-q4_0.gguf"]
    require(model+"  model.gguf" in environment and "memory_max=201326592" in environment and
            "swap_max=0" in environment, "upstream model/limits")
    results = []
    for mode in MODES:
        require((folder/(mode+".rc")).read_text().strip()=="0", f"upstream {mode} exit")
        data = json.loads((folder/(mode+".stdout")).read_text())
        require([(v["n_prompt"],v["n_gen"]) for v in data]==[(16,0),(0,16)], "expected PP16/TG16")
        stderr = (folder/(mode+".stderr")).read_text()
        if mode!="mmap":
            threads = int(mode=="prefetch")
            require(f"prefetch threads={threads}, streaming tensors=291, release_after_use=true" in stderr,
                    "benchmark did not stream")
        for row in data:
            require(row["build_commit"].startswith("2008414") and row["n_threads"]==1 and
                    row["use_mmap"]==(mode=="mmap") and row["n_batch"]==row["n_ubatch"]==16, "benchmark setup")
            require(len(row["samples_ns"])==3 and min(row["samples_ns"])>0, "benchmark samples")
            avg = sum(16e9/t for t in row["samples_ns"])/3
            require(abs(avg-row["avg_ts"])<0.001, "inconsistent benchmark mean")
            results.append(dict(mode=mode,test="pp16" if row["n_prompt"] else "tg16",n=3,
                                mean_tok_s=row["avg_ts"],stdev_tok_s=row["stddev_ts"],
                                median_ms_per_token=round(median(row["samples_ns"])/16e6,5)))
    return results


def diagnostics(raw):
    rows = []
    for label in ["probe","window","full","patched","smol-stream","smol-f16",
                  "smol-budget","smol-stream-f16","smol360-budget","qwen-trace","qwen-compatible"]:
        folder = raw/label
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.stderr")):
            stem = path.name.removesuffix(".stderr")
            rc_file = folder/(stem+".rc")
            rc = int(rc_file.read_text() if rc_file.exists() else fields(folder/(stem+".meta"))["rc"])
            log = path.read_text()
            status = re.search(r"prefetch threads=(\d+), streaming tensors=\d+, release_after_use=(\w+)",log)
            failure = re.search(r"not enough space in the buffer to allocate ([^ ]+) \(needed (\d+), available (\d+)\)",log)
            rows.append(dict(suite=label,case=stem,rc=rc,active_threads=status[1] if status else "",
                             release=status[2] if status else "",failed_tensor=failure[1] if failure else "",
                             missing_bytes=int(failure[2])-int(failure[3]) if failure else ""))
    return rows


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    runs,summary,traces = [],[],[]
    for model,trace,suites,limits,am,nodes in SPECS:
        build = "cmake-qwen846.txt" if model=="qwen" else "cmake.txt"
        weights = "quantize.txt" if model=="qwen" else f"quantize-{model}.txt"
        filename = "smol-f16.gguf" if model=="smol" else f"{model}-q4_0.gguf"
        bins = hashes(a.raw/build)
        checkpoint = hashes(a.raw/weights)[filename]
        reference = {}
        for i,name in enumerate([trace,*suites]):
            folder = a.raw/name
            env = fields(folder/"environment.txt")
            trace_run = i == 0
            nrep,count = (1,3) if trace_run else (6,16)
            limit = limits[max(0,i-1)]
            require(env["model.gguf"]==checkpoint and
                    all(env[k]==bins[k] for k in ["llama-cli","flexinfer-cli"]), f"{name}: executable/model hashes")
            require(env["am"]==am and int(env["repeats"])==nrep and int(env["tokens"])==count and
                    bool(int(env["trace"]))==trace_run, f"{name}: suite config")
            require(int(env["memory.max"])==limit*MIB and env["memory.swap.max"]=="0"
                    and env["affinity"]=="[0, 1]", f"{name}: cgroup")
            require(len(list(folder.glob("*.meta")))==3*nrep, f"{name}: incomplete")
            for mode in MODES:
                rows = []
                for j in range(1,nrep+1):
                    row, output = parse(folder,f"r{j:02d}-{mode}",mode,env,model,nodes,trace_run)
                    require(reference.setdefault(count,output)==output, f"{name}: differing greedy text")
                    rows.append(row)
                if trace_run:
                    traces.append(trace_info(folder,model,mode))
                    continue
                runs.extend(rows)
                item = dict(suite=name,mode=mode,cap_mib=limit,n=nrep)
                for col in list(rows[0])[4:]:
                    vals = [r[col] for r in rows]
                    item[col] = round(median(vals),5)
                    if col in {"decode_ms","total_ms"}:
                        item[col+"_min"],item[col+"_max"] = min(vals),max(vals)
                summary.append(item)
                print(name,mode,item["decode_ms"],item["total_ms"],item["maxrss_mib"],item["read_mib"])
    a.out.mkdir(exist_ok=True,parents=True)
    table(a.out/"runs.csv",runs)
    table(a.out/"medians.csv",summary)
    table(a.out/"traces.csv",traces)
    table(a.out/"upstream.csv",upstream(a.raw))
    attempts = diagnostics(a.raw)
    if attempts:
        table(a.out/"diagnostics.csv",attempts)
    print(f"Verified {len(runs)} timed executions and {len(traces)} independent syscall traces")


if __name__=="__main__":
    main()
