#!/usr/bin/env python3
"""Measure the artifact's CLI programs inside a new, isolated Linux container."""
from argparse import ArgumentParser
from pathlib import Path
import ctypes
import hashlib
import mmap
import os
import resource
import shlex
import subprocess
import time

CG = Path("/sys/fs/cgroup")
MODEL = Path("/tmp/model.gguf")
BIN = Path(os.getenv("FLEX_BIN", "/work/bin"))
PROMPT = "Once upon"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def cold_pages():
    """Flush just the test file and measure Linux guest residency without faulting it."""
    page = mmap.PAGESIZE
    with MODEL.open("rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as m:
            start = ctypes.addressof(ctypes.c_char.from_buffer(m))
            pages = (ctypes.c_ubyte * ((len(m) + page - 1)//page))()
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.mincore(ctypes.c_void_p(start), ctypes.c_size_t(len(m)), pages) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            return sum(x & 1 for x in pages)


def counters(path):
    return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}


def run(directory, label, mode, am, n, trace):
    command = [str(BIN/"llama-cli")] if mode == "mmap" else [
        str(BIN/"flexinfer-cli"), "-am", am, "-tp", "1" if mode == "prefetch" else "0"]
    command += ["-m", str(MODEL), "-p", PROMPT, "-t", "1", "-tb", "1", "-c", "512",
                "-b", "16", "-ub", "16", "-n", str(n), "-s", "1", "--temp", "0",
                "--repeat-penalty", "1", "--no-warmup", "--verbose-prompt", "--no-display-prompt",
                "--simple-io"]
    if trace:
        command = ["strace", "-qq", "-f", "-s", "0", "-e", "trace=pread64,mlock,openat",
                   "-o", str(directory/(label+".trace")), *command]
    meta = directory/(label+".meta")
    resident = cold_pages()
    if resident:
        time.sleep(0.2)
        resident = cold_pages()
    meta.write_text(f"command={shlex.join(command)}\nmode={mode}\nrequested={n}\n"
                    f"resident_pages_before={resident}\n")
    start_events = counters(CG/"memory.events")
    high_locked = high_swap = high_threads = 0
    with (directory/(label+".stdout")).open("xb") as out, (directory/(label+".stderr")).open("xb") as err:
        start = time.monotonic()
        p = subprocess.Popen(command, stdout=out, stderr=err, stdin=subprocess.DEVNULL, cwd="/tmp")
        status_file = Path(f"/proc/{p.pid}/status")
        while True:
            pid, status, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                p.returncode = os.waitstatus_to_exitcode(status)
                break
            if time.monotonic() - start > 150:
                p.kill()
                p.wait()
                raise TimeoutError(label)
            try:
                for line in status_file.read_text().splitlines():
                    if line.startswith("VmLck:"):
                        high_locked = max(high_locked, int(line.split()[1]))
                    elif line.startswith("VmSwap:"):
                        high_swap = max(high_swap, int(line.split()[1]))
                    elif line.startswith("Threads:"):
                        high_threads = max(high_threads, int(line.split()[1]))
            except (FileNotFoundError, ProcessLookupError):
                pass
            time.sleep(0.02)
    elapsed = time.monotonic() - start
    end_events = counters(CG/"memory.events")
    with meta.open("a") as f:
        for k,v in dict(rc=p.returncode, wall_s=round(elapsed,6), user_s=usage.ru_utime,
                        system_s=usage.ru_stime, maxrss_kib=usage.ru_maxrss, maxlocked_kib=high_locked,
                        maxswap_kib=high_swap, maxthreads=high_threads, majflt=usage.ru_majflt,
                        minflt=usage.ru_minflt, inblock=usage.ru_inblock, outblock=usage.ru_oublock,
                        oom_kill=end_events["oom_kill"]-start_events["oom_kill"],
                        memory_events_max=end_events["max"]-start_events["max"]).items():
            f.write(f"{k}={v}\n")
    print(f"{label}: rc={p.returncode}, initial_pages={resident}, "
          f"peak={usage.ru_maxrss/1024:.2f} MiB, read={usage.ru_inblock/2048:.2f} MiB", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"see {label}.stderr")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--model", default=Path("/work/qwen-q4_0.gguf"), type=Path)
    p.add_argument("--am", default="0.5")
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if not (1 <= args.repeats <= 99 and 2 <= args.tokens <= 128):
        p.error("invalid repeat/token count")
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    if MODEL.exists():
        raise FileExistsError(MODEL)
    # A single copy_file_range/sendfile can pin more pages than the test
    # limit before inference starts. Stage in bounded chunks and discard each.
    print("staging", args.model.name, flush=True)
    with args.model.open("rb") as src, MODEL.open("xb") as dest:
        while data := src.read(4 * 1024**2):
            dest.write(data)
            dest.flush()
            os.fdatasync(dest.fileno())
            os.posix_fadvise(dest.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.fsync(dest.fileno())
    print("model staged", flush=True)
    with (directory/"environment.txt").open("x") as f:
        f.write(f"linux={os.uname().release} {os.uname().machine}\n")
        f.write(f"affinity={sorted(os.sched_getaffinity(0))}\npage={mmap.PAGESIZE}\n")
        f.write(f"memlock={resource.getrlimit(resource.RLIMIT_MEMLOCK)}\n")
        for limit in ["memory.max","memory.swap.max","cpu.max"]:
            f.write(f"{limit}={(CG/limit).read_text().strip()}\n")
        f.write(f"am={args.am}\nrepeats={args.repeats}\ntokens={args.tokens}\ntrace={int(args.trace)}\n")
        for path in [MODEL, BIN/"llama-cli", BIN/"flexinfer-cli"]:
            f.write(f"{path.name}={sha(path)}\n")
    orders = [("mmap","sync","prefetch"),("sync","prefetch","mmap"),("prefetch","mmap","sync")]
    orders += [tuple(reversed(row)) for row in orders]
    for i in range(args.repeats):
        for mode in orders[i%6]:
            run(directory, f"r{i+1:02d}-{mode}", mode, args.am, args.tokens, args.trace)


if __name__ == "__main__":
    main()
