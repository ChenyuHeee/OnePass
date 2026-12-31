#!/usr/bin/env python3
"""Verify the engineering record without the model, compiler, board or network."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import csv
import re

import bounds
import recovery
import replay
from replay import ROOT, RESULTS, MODEL, NAMES, STORY, check, control, digest, fields
from stage import DATA, VARIANTS, hashes, source, validate_inputs

spec=spec_from_file_location("a7_guest_trace",ROOT/"onepass/trace.py")
guest=module_from_spec(spec)
spec.loader.exec_module(guest)
LINUX=DATA/"linux"
X86=DATA/"portable/x86_64"
BOARD=RESULTS/"board/deep-h1-deep6.txt"
REFERENCE=RESULTS/"deep-reference/ref-h1-deep6.txt"
OLD=(STORY,BOARD,REFERENCE,RESULTS/"deep-reference/inputs.sha256",RESULTS/"analysis/effects.csv",
     RESULTS/"planner/intervals.csv",RESULTS/"planner/joint.csv")
SUMS=DATA/"SHA256SUMS"


def manifest():
    paths=set(OLD)|{ROOT/p for p in replay.CODE}|{ROOT/"repack.c"}
    for root in (DATA,ROOT/"onepass"):
        paths.update(p for p in root.rglob("*") if p.is_file() and p!=SUMS
                     and "__pycache__" not in p.parts and p.name!=".DS_Store")
    return "".join(f"{digest(f)}  {f.relative_to(ROOT)}\n" for f in sorted(paths))


def host(binaries):
    ids=hashes(X86/"inputs.sha256")
    check(set(ids)==set(replay.CODE)|set(NAMES)|{"model.a7q4c","model.a7q4c.sums"},"host inputs")
    check((ids["model.a7q4c"],ids["model.a7q4c.sums"])==MODEL,"model input")
    for name in replay.CODE:
        check(digest(source("portable",name))==ids[name],"portable source "+name)
    rows=[replay.compare(X86,case) for case in replay.CASES]
    check(bounds.as_csv(rows)==(X86/"summary.csv").read_text(),"Linux program records")
    final=hashes(LINUX/"files.sha256")
    for name,h in final.items():
        if name.startswith("out/"):
            if binaries:
                check(digest(binaries/"linux"/name[4:])==h,name)
        else:
            check(digest(ROOT/name)==h,name)
    for name in NAMES:
        check(final["out/onepass/"+name]==ids[name],"final Linux executable "+name)
    check((LINUX/"comparison.txt").read_text().splitlines()==["identical "+n for n in NAMES],
          "x86 build identity")
    mem=(LINUX/"memory.txt").read_text()
    check("ERROR SUMMARY: 0 errors" in mem and "in use at exit: 0 bytes" in mem and
          "524800 layouts" in mem,"Valgrind check")
    check("-fsanitize=undefined -fsanitize-undefined-trap-on-error" in (LINUX/"sanitize.txt").read_text(),
          "undefined behavior build")
    if binaries:
        for name,h in hashes(LINUX/"sanitize.txt").items():
            check(digest(binaries/"linux"/name[4:])==h,"instrumented binary")
    safe=(LINUX/"sanitize-cut.txt").read_text()
    replay.onepass(safe,241,3)
    check(safe.endswith("exit rc=0\n") and control(safe)==control((X86/"cut-b6.txt").read_text()),
          "instrumented cutover")
    print(f"Linux: {len(rows)} inputs, {sum(r['programs'] for r in rows)} inferences, "
          f"{sum(r['outputs']*r['programs'] for r in rows)} generated tokens, matching controls.")
    print(recovery.verify(DATA/"recovery",expected_binary=ids[NAMES[0]]))


def paths(binaries):
    folder=DATA/"paths"
    ids=hashes(folder/"inputs.sha256")
    check((ids["model.a7q4c"],ids["model.a7q4c.sums"])==MODEL,"row audit model")
    for name,h in ids.items():
        if name not in ("paths","model.a7q4c","model.a7q4c.sums"):
            check(digest(ROOT/name)==h,"row audit "+name)
    if binaries:
        check(digest(binaries/"linux/paths")==ids["paths"],"row audit ELF")
    rows=bounds.read(folder/"rows.csv")
    shapes=[("q",896,14),("k",128,14),("v",128,14),("o",896,14),
            ("gate",4864,14),("up",4864,14),("down",896,76)]
    expected=[(l,*s) for l in range(1,25) for s in shapes]+[(0,"head",151936,14)]
    check(len(rows)==len(expected),"model coverage")
    for r,(l,m,n,k) in zip(rows,expected):
        check((int(r["layer"]),r["matrix"],int(r["rows"]),int(r["groups_per_row"]))==(l,m,n,k)
              and int(r["zero_groups"])==int(r["fallback_rows"])==0 and
              int(r["fixed_products"])==n*k and int(r["scalar_pairs"])==32*n*k and
              int(r["four_pairs"])==(32*n*k if l else 0),"unexpected tensor: "+m)
    base=sum(int(r["scalar_pairs"]) for r in rows[:-1])*64
    new=sum(int(r["four_pairs"]) for r in rows[:-1])*16
    check((base,new)==(11450449920,2862612480),"logical pair expansions")
    print(f"Model: 168 projections plus the vocabulary. For P=64, body pair expansions {base} -> {new}.")


def story():
    ref=REFERENCE.read_text()
    old=BOARD.read_text()
    meta=hashes(RESULTS/"deep-reference/inputs.sha256")
    check(tuple(meta["/in/qwen2.5.reference.a7q4c"+s] for s in ("",".sums"))==MODEL and
          meta["/in/qwen2.5.reference.a7q4"]==recovery.WIDE,"legacy weights")
    tokens,checks=control(ref)
    check(control(old)==(tokens,checks) and [r.split()[1] for r in tokens]==["13","1634"] and
          checks==["9859132d50749fb2","9ad1cd68d7455072"],"board reference")
    check(fields(old,"plan")[0]["fill"]=="eager" and
          fields(old,"done")[0]["first_token_s"]=="3640.284" and
          fields(old,"done")[0]["total_s"]=="3752.488","h1 timing")
    pre=fields(old,"prefill")
    dec=fields(old,"decode")[0]
    check(len(pre)==8 and len(fields(old,"decode"))==1 and
          max(float(s["wait_s"]) for s in pre[:7])==0.428 and
          [dec[k] for k in ("elapsed","read_s","wait_s","matvec_s","retries","fallback_rows")]==
          ["112.129","70.887","1.881","65.800","6","1"],"board counters")
    effects=bounds.read(RESULTS/"analysis/effects.csv")
    check({r["metric"]:round(float(r["paired_delta"]),2) for r in effects if
           r["suite"]=="deep" and r["metric"] in ("total_s","peak_rss_mib","mmc_mib")}==
          dict(total_s=-44.34,peak_rss_mib=22.74,mmc_mib=-184.87),"paired board effects")
    for version in ("portable","rv32"):
        raw=(DATA/VARIANTS[version]/"story.txt").read_text()
        check(raw.splitlines()[0]=="args "+" ".join(replay.args("story",NAMES[0])) and
              raw.endswith("exit rc=0\n") and control(raw)==(tokens,checks),"RV32 story "+version)
        replay.onepass(raw,64,2)
    print("RV32: both full story runs match the A7 and RV32 reference, including top five and logit checks.")


def counters(binaries,raw_pcs):
    baseline={}
    for version,sub in VARIANTS.items():
        folder=DATA/sub
        validate_inputs(version)
        if raw_pcs:
            raw=(raw_pcs/sub/"build.txt").read_bytes()
            transcript=(folder/"build.txt").read_text()
            check("Original transcript SHA-256 "+sha256(raw).hexdigest() in transcript,
                  "original build transcript")
            check(hashes(raw_pcs/sub/"build.txt")==hashes(folder/"build.txt"),
                  "raw build identities")
        ids=hashes(folder/"build.txt")
        check((ids["/in/model.a7q4c"],ids["/in/model.a7q4c.sums"])==MODEL and
              ids["/in/prompt.txt"]==digest(STORY),"RV32 inputs")
        check((folder/"check.txt").read_text()==
              "1024 bitwise dot comparisons passed, including zero and fallback scales\n"
              "524800 layouts, 3072 complete matrix walks, max unused 11968 bytes\n","RV32 unit tests")
        if binaries:
            for name,h in ids.items():
                if name.startswith("/out/bin/"):
                    check(digest(binaries/version/Path(name).name)==h,"RV32 ELF "+name)
        for width in (14,76):
            prefix=f"rv32-{width}"
            record=hashes(folder/(prefix+".sha256"))
            pcs=guest.load_pcs(folder,width)
            check(sha256(guest.original(pcs)).hexdigest()==record[prefix+".pc"],"full PC stream")
            if raw_pcs:
                packed=raw_pcs/sub/(prefix+".pc.bz2")
                check(digest(packed)==record[packed.name] and
                      guest.bz2.decompress(packed.read_bytes())==guest.original(pcs),"original RV32 trace")
        guest.verify(folder,binaries/version/"count" if binaries else None)
        with (folder/"counts.csv").open() as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            width=int(row["groups"])
            if row["kernel"]=="single_four":
                check(row==baseline.setdefault(width,row),"unstable scalar kernel")
            elif version=="rv32":
                scalar=baseline[width]
                check(row["multiplies"]==scalar["multiplies"] and
                      int(row["left12"])*4==int(scalar["left12"]) and
                      int(row["sp_stores"])==92,"assembly comparison")
                saved=100*(1-int(row["instructions"])/int(scalar["instructions"]))
                print(f"RV32 {width*64} columns: {scalar['instructions']} -> {row['instructions']} instructions "
                      f"(-{saved:.2f}%).")


def audit(binaries=None,raw_pcs=None,seal=False):
    host(binaries)
    paths(binaries)
    story()
    counters(binaries,raw_pcs)
    print("Length arithmetic:",bounds.validate().splitlines()[1])
    if binaries:
        check(digest(binaries/"b6")==hashes(RESULTS/"deep-reference/inputs.sha256")["/in/runner"],
              "board B6 executable")
    if seal:
        with SUMS.open("x") as f:
            f.write(manifest())
    check(manifest()==SUMS.read_text(),"engineering record manifest")
    print(f"Verified {len(hashes(SUMS))} source and evidence files.")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--binaries",type=Path,help="also verify archived OS and RV32 executables")
    cli.add_argument("--raw-pcs",type=Path,help="compare ordered ranges to the archived compressed PC streams")
    cli.add_argument("--seal",action="store_true",help="write a new manifest, refuse to overwrite")
    a=cli.parse_args()
    audit(a.binaries,a.raw_pcs,a.seal)
