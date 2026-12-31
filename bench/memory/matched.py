#!/usr/bin/env python3
"""Run the exact prefill or sustained decode workload in a temporary model directory."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
from host import signature,digest
from analyze import extract, one, require

p = ArgumentParser(description=__doc__)
p.add_argument("runner",type=Path)
p.add_argument("model",type=Path)
p.add_argument("fallback",type=Path)
p.add_argument("output",type=Path)
p.add_argument("--sustain",action="store_true",help="16 outputs instead of 16 inputs")
a = p.parse_args()
round_id = "d1" if a.sustain else "w1"
cases = ["seq2","seq3","seq4first","seq6first"] if a.sustain else ["wide4","wide6c","wide6"]
a.output.mkdir(exist_ok=False,parents=True)
paths = {"runner":a.runner, "qwen2.5.reference.a7q4c":a.model,
         "qwen2.5.reference.a7q4c.sums":Path(str(a.model)+".sums"),
         "qwen2.5.reference.a7q4":a.fallback}
(a.output/"inputs.sha256").write_text("".join(f"{digest(f)}  {name}\n" for name,f in paths.items()))
with TemporaryDirectory() as d:
    for name,path in paths.items():
        (Path(d)/name).symlink_to(path.resolve())
    proc = subprocess.run(["sh",str(Path(__file__).resolve().with_suffix(".sh")),"host",round_id],
                          cwd=d,env=dict(os.environ,A7_MATCHED_HOST="1",A7_MODEL_DIR="."),
                          check=True,capture_output=True,timeout=600)
    (a.output/"host.console").write_bytes(proc.stdout+proc.stderr)
    ref = None
    for tag in cases:
        data = (Path(d)/f"host-{round_id}-{tag}.txt").read_bytes()
        (a.output/f"{tag}.txt").write_bytes(data)
        log = data.decode()
        require(len(signature(log)[1])==(16 if a.sustain else 2) and one(log,"exit")["rc"]=="0",
                "incomplete output")
        if ref is None:
            ref = signature(log)
        require(ref==signature(log),"different logits")
        evictions = [int(t["evicted"]) for t in extract(log,"traffic")]
        expected = ([0]*11+[1]*5 if tag=="seq6first" else [0]*16) if a.sustain else (
                   [0,1,1] if tag=="wide6" else [0,0,0])
        require(evictions == expected,"unexpected eviction count")
        print(tag,evictions,"last checksum",ref[1][-1])
