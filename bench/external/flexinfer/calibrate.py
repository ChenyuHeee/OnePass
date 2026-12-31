#!/usr/bin/env python3
"""Find budgets for which unmodified SmolLM2 streaming actually finishes."""
from pathlib import Path
from argparse import ArgumentParser
import re
import resource
import shlex
import shutil
import subprocess
from measure import BIN, MODEL, sha

p = ArgumentParser(description=__doc__)
p.add_argument("label")
p.add_argument("budgets", nargs="+")
p.add_argument("--model", type=Path, default=Path("/work/smol-q4_0.gguf"))
a = p.parse_args()
out = Path("/work")/a.label
out.mkdir(exist_ok=False)
resource.setrlimit(resource.RLIMIT_CORE, (0,0))
if MODEL.exists():
    raise FileExistsError(MODEL)
shutil.copyfile(a.model, MODEL)
(out/"inputs.sha256").write_text("".join(f"{sha(x)}  {x.name}\n" for x in (MODEL,BIN/"flexinfer-cli")))
for am in a.budgets:
    if not re.fullmatch("0[.][0-9]+", am):
        raise ValueError(am)
    cmd = [str(BIN/"flexinfer-cli"), "-am", am, "-tp", "1", "-m", str(MODEL),
           "-p", "Once upon", "-t", "1", "-tb", "1", "-c", "512", "-b", "16", "-ub", "16",
           "-n", "8", "-s", "1","--temp","0","--repeat-penalty","1","--no-warmup","--verbose-prompt",
           "--no-display-prompt","--simple-io"]
    proc = subprocess.run(["timeout","-k","2s","20s",*cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          stdin=subprocess.DEVNULL, cwd="/tmp")
    (out/(am+".stdout")).write_bytes(proc.stdout)
    (out/(am+".stderr")).write_bytes(proc.stderr)
    (out/(am+".meta")).write_text(f"command={shlex.join(cmd)}\nrc={proc.returncode}\n")
    lines = [t for t in proc.stderr.decode(errors="replace").splitlines()
             if "not enough space in the buffer to allocate" in t or "prefetch threads=" in t]
    print(am, proc.returncode, lines[-1] if lines else proc.stdout[:40], flush=True)
