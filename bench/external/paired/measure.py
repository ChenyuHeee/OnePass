"""Run paired, equal-output system tests for the two Qwen representations on Linux."""
import ctypes
import hashlib
import mmap
import os
from pathlib import Path
import resource
import shlex
import subprocess
import sys
import time

CG = Path("/sys/fs/cgroup")
GGUF = Path("/tmp/model.gguf")
COMPACT = Path("/tmp/model.a7q4c")
INDEX = Path(str(COMPACT)+".sums")
BASE = ["B0","B3","B6","llama"]
LOW = BASE+["B2","B4"]
HIGH = BASE+["sync","prefetch"]


def orders(limit):
    modes = LOW if limit==128 else HIGH
    # Balanced Latin square. Each method occupies each position once,
    # each ordered pair of distinct methods occurs once as neighbors.
    return [[modes[(j+k)%6] for k in [0,1,5,2,4,3]] for j in range(6)]


def args(mode, n=3):
    if mode.startswith("B"):
        cap = "52" if mode in {"B3","B4"} else "64"
        return ["/tmp/bin/a7-qwen", "--policy", mode, "--cold", "--profile", "--ctx", "512",
                "--cache-mib", cap, "--tile-kib", "512", "--budget-mib", "80", "--batch", "4",
                "--new", str(n), str(COMPACT),"12522","5193"]
    exe = ["/work/bin/llama-cli"] if mode=="llama" else [
          "/work/bin-qwen846/flexinfer-cli","-am","0.652","-tp",str(int(mode=="prefetch"))]
    return exe+["-m",str(GGUF),"-p","Once upon","-t","1","-tb","1","-c","512","-b","16","-ub","16",
                "-n",str(n),"-s","1","--temp","0","--repeat-penalty","1","--no-warmup","--verbose-prompt",
                "--no-display-prompt","--simple-io"]


def stage(src,dst):
    h = hashlib.sha256()
    with Path(src).open("rb") as a, dst.open("xb") as b:
        for buf in iter(lambda:a.read(4*2**20),b""):
            h.update(buf)
            b.write(buf)
            b.flush()
            os.fdatasync(b.fileno())
            os.posix_fadvise(b.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    return h.hexdigest()


def cold(path):
    with path.open("rb") as f:
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as m:
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(m))
            pages = (ctypes.c_ubyte*((len(m)+mmap.PAGESIZE-1)//mmap.PAGESIZE))()
            libc = ctypes.CDLL(None,use_errno=True)
            if libc.mincore(ctypes.c_void_p(ptr),ctypes.c_size_t(len(m)),pages)!=0:
                raise OSError(ctypes.get_errno(),"mincore")
            return sum(b&1 for b in pages)


def events():
    return {k:int(v) for k,v in (s.split() for s in (CG/"memory.events").read_text().splitlines())}


def run(out,label,mode,n=3):
    # Keep unused model files from competing with the next process.
    for i in range(4):
        before = [cold(f) for f in [COMPACT,INDEX,GGUF]]
        if not any(before):
            break
        time.sleep(0.20)
    if any(before):
        raise RuntimeError(f"could not discard {before}")
    cmd = args(mode,n)
    start = events()
    with (out/(label+".stdout")).open("xb") as stdout, (out/(label+".stderr")).open("xb") as stderr:
        begin = time.monotonic_ns()
        p = subprocess.Popen(cmd,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,cwd="/tmp")
        _, code, stat = os.wait4(p.pid,0)
        wall_ns = time.monotonic_ns()-begin
        p.returncode = os.waitstatus_to_exitcode(code)
    end = events()
    meta = dict(command=shlex.join(cmd),mode=mode,resident_pages=",".join(map(str,before)),
                rc=p.returncode,wall_ns=wall_ns,user_s=stat.ru_utime,system_s=stat.ru_stime,
                maxrss_kib=stat.ru_maxrss,major=stat.ru_majflt,minor=stat.ru_minflt,
                inblock=stat.ru_inblock,outblock=stat.ru_oublock,oom_kill=end["oom_kill"]-start["oom_kill"],
                limit_events=end["max"]-start["max"])
    (out/(label+".meta")).write_text("".join(f"{k}={v}\n" for k,v in meta.items()))
    print(out.name,label,p.returncode,round(wall_ns/1e6,2),stat.ru_maxrss/1024,stat.ru_inblock/2048,flush=True)
    if p.returncode!=0:
        raise RuntimeError(label+" failed")


def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    out = Path(sys.argv[1])
    limit = int(out.name)
    if limit not in [128,512]:
        raise ValueError(limit)
    with (out/"environment.txt").open("x") as log:
        for key in ["memory.max","memory.swap.max","cpu.max"]:
            log.write(f"{key}={(CG/key).read_text().strip()}\n")
        log.write(f"kernel={os.uname().release} {os.uname().machine}\n")
        log.write(f"affinity={sorted(os.sched_getaffinity(0))}\n")
        log.write(f"memlock={resource.getrlimit(resource.RLIMIT_MEMLOCK)}\n")
        log.write(f"pagesize={mmap.PAGESIZE}\n")
        for src,dest in [("/in/model.a7q4c",COMPACT),("/in/model.a7q4c.sums",INDEX),
                         ("/work/qwen-q4_0.gguf",GGUF)]:
            log.write(f"{dest.name}={stage(src,dest)}\n")
        log.write("order="+" ".join(",".join(row) for row in orders(limit))+"\n")
    for i,row in enumerate(orders(limit),1):
        for mode in row:
            run(out,f"r{i:02d}-{mode}",mode)
    if limit==512:
        # A separate longer-output test to disclose the first divergence.
        for mode in ["B3","llama"]:
            run(out,"long-"+mode,mode,16)


if __name__=="__main__":
    main()
