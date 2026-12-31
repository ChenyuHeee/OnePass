#!/usr/bin/env python3
"""Recreate the layer experiments in a temporary directory. No device or weights required."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import audit
import check_host
import check_split
import layers
import microcheck
import reader
import splitcheck
import weights
from capture import HERE, digest
from holdout import NAMES
from inputs import CASES
from inventory import primary_only


def sanitized(folder):
    """Match the Linux memory checks against the same placement and input histories."""
    saved=folder/"sanitizer"
    log=saved/"build.txt"
    versions=audit.checks(log)
    alt=audit.checks(folder/"weights"/"raw"/"inputs.sha256")
    state=audit.checks(folder/"raw"/"voyage"/"state.sha256")
    expected={s:alt[s] for s in ("byte-layout.c","tier.c","reference.a7q4c","reference.a7q4c.sums")}
    expected.update(state)
    expected["check_host.py"]=digest(HERE/"check_host.py")
    expected["decoder.c"]=audit.checks(folder/"decodes"/"inputs.sha256")["compare.c"]
    audit.require(set(versions)==set(expected)|{"decoder","tier"}
                  and all(versions[k]==v for k,v in expected.items())
                  and versions["tier"]!=versions["decoder"],"sanitizer inputs")
    audit.require(all(" ".join(a) in log.read_text().splitlines()
                      for a in (check_host.FLAGS,check_host.ARGS)),"sanitizer build")
    placement=layers.records((folder/"weights"/"raw"/"voyage"/"control-forced.txt").read_text(),
                             "placement")
    paths={"build.txt"}
    signatures={}
    for mode,names in check_host.JOBS.items():
        for name in names:
            paths.add(name+".txt")
            text=(saved/(name+".txt")).read_text()
            d="layer-runs" if mode=="tier" else "decodes"
            base=(folder/d/"voyage"/(name+"-forced.txt")).read_text()
            audit.require(text.splitlines()[0]==base.splitlines()[0] and text.endswith("exit rc=0\n")
                          and not any(s in text for s in ("Sanitizer","runtime error:","ERROR:")),
                          "sanitizer report or request mismatch "+name)
            audit.require(layers.records(text,"placement")==placement,"sanitizer placement")
            for kind,fields in [("choice","step input target heads"),
                                ("traffic","pos read_bytes mapped_bytes hit_bytes cached kv_used kv_pool evicted"),
                                ("decode","pos retries fallback_rows")]:
                trials,ref=(layers.records(s,kind) for s in (text,base))
                audit.require(len(trials)==len(ref)==8 and
                              all(a[k]==b[k] for a,b in zip(trials,ref) for k in fields.split()),
                              "sanitizer "+kind+" "+name)
            signatures[name]=audit.signature(text)[1]
    audit.require({p.name for p in saved.iterdir()}==paths,"sanitizer files")
    audit.require(len(signatures["control"])==8 and
                  signatures["grouped-256-64"]==signatures["control"],"sanitizer group mismatch")
    print("Verified seven ASan/UBSan trials with 56 decoder steps at 1,017 to 1,024 positions")


def replay(root,out,states):
    folder=root/"kv-index"
    for name in (*CASES,*NAMES):
        path=states/(name+".f32")
        source=folder if name in CASES else folder/"holdout"
        expected=(source/"raw"/name/"state.sha256").read_text()
        audit.require(expected==f"{digest(path)}  {path.name}\n","state mismatch "+name)
    dest=out/"masks"
    subprocess.run([sys.executable,HERE/"measure.py",folder/"raw",states,dest],check=True)
    for path in dest.glob("*.csv"):
        audit.require(path.read_bytes()==(folder/"masks"/path.name).read_bytes(),"different "+path.name)
    print("Verified eight dense state files and all fifty regenerated per-layer mask sets")


def verify(root,out,host_only,states,logits=None):
    folder=root/"kv-index"
    audit.build(root,out)
    layers.build(root,out,host_only)
    weights.build(root,out/"weights")
    sanitized(folder)
    splitcheck.build(root,out/"split",logits)
    check_split.verify(folder)
    kernel_board=not host_only and not primary_only(root)
    microcheck.build(root,out/"kernel",not kernel_board)
    names=audit.TABLES+[x for x in layers.TABLES if not (host_only and x=="layer-board")]
    expected={f+".csv" for f in names}|{"weights/"+f+".csv" for f in weights.TABLES}
    expected|={"split/"+f+".csv" for f in splitcheck.TABLES}
    if not host_only:
        if kernel_board:
            expected|={"kernel/"+f+".csv" for f in microcheck.TABLES}
        audit.require(reader.render(folder).encode()==(folder/"report.html").read_bytes(),
                      "per-layer reader differs from measurements")
    audit.require({str(p.relative_to(out)) for p in out.rglob("*.csv")}==expected,"table coverage")
    for f in expected:
        audit.require((out/f).read_bytes()==(folder/f).read_bytes(),"changed "+f)
    if states:
        replay(root,out,states)
    scope=("Host experiment and calibrations only." if host_only else
           "Includes 48 isolated A7 timings." if kernel_board else
           "Includes all three A7 pairs. Isolated kernels have calibration data only.")
    print(f"Verified {len(expected)} per-layer and KV tables. "+scope)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--host-only",action="store_true")
    p.add_argument("--states",type=Path,help="also regenerate all masks with NumPy and eight .f32 files")
    p.add_argument("--logits",type=Path,help="recompute full-vocabulary distances with NumPy")
    args=p.parse_args()
    with TemporaryDirectory() as temp:
        verify(args.root.resolve(),Path(temp),args.host_only,args.states,args.logits)
