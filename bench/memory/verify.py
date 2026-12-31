#!/usr/bin/env python3
"""Offline verification. Recalculate the archived tables without changing measurement files."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import shutil
import subprocess
import sys

from analyze import SUITES, SUSTAIN, extract, one, read_case, require
import checkpoint
import inventory
from detail import examine, tiles_from
from effects import TABLES, build as effects
from host import digest, signature
from report import render
from numerics import check_trace, validate as validate_numerics
from persist import NAMES, identity
from resume import NEW, old_session
from version import check as check_version

HERE = Path(__file__).resolve().parent
FLEX = HERE.parent / "external" / "flexinfer"


def manifest(root, name="SHA256SUMS"):
    files = sorted(f for f in root.rglob("*") if f.is_file() and f != root/name
                   and f.name!=".DS_Store")
    require(not any(f.is_symlink() for f in files), "unexpected symlink")
    return "".join(f"{digest(f)}  {f.relative_to(root).as_posix()}\n" for f in files)


def hashes(path):
    return re.findall(r"^([a-f0-9]{64})  (.+)$",path.read_text(),re.M)


def run(script, *args):
    proc = subprocess.run([sys.executable, str(script), *map(str,args)],
                          stdout=subprocess.PIPE, text=True)
    if proc.returncode:
        raise RuntimeError(f"{script.name} failed\n{proc.stdout}")
    print(proc.stdout.strip().splitlines()[-1])


def compare(actual, expected, names):
    for name in names:
        file = name+".csv"
        require((actual/file).read_bytes()==(expected/file).read_bytes(), f"different {expected/file}")


def host(root):
    reference = root/"host"
    original = [d for d,_ in hashes(reference/"inputs.sha256")]
    require(len(original)==4, "host inputs")
    raw = root/"quality"/"raw"
    short = signature((reference/"legacy.txt").read_text())
    long = signature((reference/"long4.txt").read_text())
    require(short[1]==["aa924581a8eecdee","c552ec96c55fdeeb","2d7ea7f3927dfe2e"] and
            long[1]==["797650630b66c88e","8b60fcbf58b09256"], "reference changed")
    for name,build in [("host","check-stream"),("asan-linux","confirm-asan"),("tsan-linux","confirm-tsan")]:
        folder = root/name
        inputs = [d for d,_ in hashes(folder/"inputs.sha256")]
        require(len(inputs)==4 and inputs[1:]==original[1:], f"{name}: model mismatch")
        log = (raw/(build+".txt")).read_text()
        require("checked 38912 exact" in log and "KV eviction and recovery passed" in log, f"{build}: tests")
        if name!="host":
            require("sidecar binding, recovery and truncation checks passed" in log and
                    inputs[0] in log, f"{build}: incomplete or different binary")
        require((folder/"layout.sha256").read_bytes()==(reference/"layout.sha256").read_bytes(),
                f"{name}: layout bytes")
        passing = ["legacy",*[f"B{i}" for i in range(7)],*[f"B{i}-first" for i in range(3,7)],
                   "B3-chunk","B5-chunk","B3-control","bad-row","long4","long8","long6","long6-first"]
        for case in passing:
            text = (folder/(case+".txt")).read_text()
            expected = long if case.startswith("long") else short
            require(signature(text)==expected and int(one(text,"done")["generated"])==len(expected[0]),
                    f"{name}/{case}: output")
            if case.startswith("long6"):
                require([t["evicted"] for t in extract(text,"traffic")]==["0","0","1"], f"{name}: growth")
            if case=="bad-row":
                require("fallback_rows=1" in text and "retry_row" in text, f"{name}: recovery")
        for case,msg in {"pool-limit":"exceed B6 pool","budget-limit":"budget",
                         "wrong-layout":"does not match","truncated":"does not match",
                         "pack":"layout_created bytes=277857984 verified_tiles=603"}.items():
            require(msg in (folder/(case+".txt")).read_text(), f"{name}/{case}: diagnostic")
    print("Native, ASan/UBSan and TSan: 60 complete model runs plus layout and error cases")
    matched = root/"matched-host"
    require([d for d,_ in hashes(matched/"inputs.sha256")]==original, "matched inputs")
    require([d for d,_ in hashes(root/"context"/"inputs.sha256")]==original[:3], "context inputs")
    console = {file:d for d,file in hashes(matched/"host.console")}
    sig = None
    for case in ("wide4","wide6c","wide6"):
        path = matched/(case+".txt")
        require(digest(path)==console["host-w1-"+case+".txt"], f"{case}: host checksum")
        text = path.read_text()
        require(one(text,"exit")["rc"]=="0" and
                [t["evicted"] for t in extract(text,"traffic")]==
                (["0","1","1"] if case=="wide6" else ["0","0","0"]), f"{case}: matched")
        if sig is None:
            sig = signature(text)
        require(sig==signature(text) and sig[1]==["46e9779624b50539","7cf097de26be701f"], case)
    return original


def offline(root, temp):
    built = hashes(root/"quality"/"raw"/"build-host.txt")
    require({name for _,name in built}=={"Makefile","run.c","stream.c","layout.c","stream.h","profile.h",
                                         "compact.c","compact.h","model.h","kernel.h","weights-check.h"},
            "incomplete build metadata")
    for expected,filename in built:
        require(digest(HERE.parents[1]/filename)==expected,f"build input changed: {filename}")
    inputs = host(root)
    deep_reference(root,inputs)
    alt = {name:d for d,name in hashes(root/"formats"/"inputs.sha256")}
    require([alt[key] for key in ["a7-qwen","compact36","compact36.sums","original40"]]==inputs,
            "different source for compatibility checks")
    run(HERE/"formats.py",root/"formats",root/"host")
    for path in ["oracle/environment.txt","math/build.txt","reference/build.txt"]:
        check_version(root/path)
    validate_numerics(root,temp)
    compare(temp,root,["numerics","math-differences"])
    tiles_from(root/"tiles.csv")
    context = temp/"context"
    context.mkdir()
    for f in (root/"context").glob("*.txt"):
        shutil.copyfile(f,context/f.name)
    run(HERE/"context.py",context)
    compare(context,root/"context",["summary","growth"])
    run(FLEX/"analyze.py",root/"flexinfer"/"raw",temp/"flexinfer")
    compare(temp/"flexinfer",root/"flexinfer",["runs","medians","traces","upstream","diagnostics"])
    run(FLEX.parent/"paired"/"analyze.py",root,temp/"paired")
    compare(temp/"paired",root/"paired",["runs","medians","blocks"])
    return inputs


def deep_reference(root, inputs):
    raw = root/"deep-reference"
    recorded = {f:d for d,f in hashes(raw/"inputs.sha256")}
    cross = {f:d for d,f in hashes(root/"quality"/"raw"/"cross.txt")}
    require(recorded["/in/runner"]==cross["/out/a7-qwen"] and
            recorded["/in/deep.sh"]==digest(HERE/"deep.sh"), "deep reference build")
    require([recorded["/in/qwen2.5.reference."+s] for s in ("a7q4c","a7q4c.sums","a7q4")]==inputs[1:],
            "deep reference inputs")
    require((raw/"ref.rc").read_text().strip()=="0","deep reference exit")
    hashes_by_file = {f:d for d,f in hashes(raw/"ref.console")}
    for filename in ("runner","deep.sh"):
        require(hashes_by_file[filename]==recorded["/in/"+filename],"deep launch identity")
    signatures = []
    for tag in ("deep4","deep6"):
        path = raw/f"ref-h1-{tag}.txt"
        require(digest(path)==hashes_by_file[path.name] and one(path.read_text(),"case")["tag"]==tag,
                "deep reference checksum")
        _,(length,signature) = read_case(path,reference=True)
        require(length==64,"deep reference prompt")
        signatures.append(signature)
    require(signatures[0]==signatures[1],"different deep reference logits")
    print("RV32 reference for 65 KV positions and four tile evictions verified")


def environment(raw, runner_hash, index_hash):
    # Keep failed collection attempts separately. A retry uses a new name on
    # the board to preserve the original script, exit status and console.
    snapshots = list(raw.glob("system*.console"))
    require(len(snapshots)==1, "expected one completed system snapshot")
    path = snapshots[0]
    name = path.stem
    require(re.fullmatch(r"system\d*",name) and path.with_suffix(".rc").read_text().strip()=="0",
            "system snapshot failed")
    text = path.read_text()
    require(text.startswith(f"session={name} epoch=") and "sector_bytes=512" in text.splitlines(),
            "snapshot label or sector size")
    measured = {file:d for d,file in hashes(path)}
    require(measured.get("runner")==runner_hash, "system snapshot: build differs")
    for script in ["board.sh","suite.sh","matched.sh","system.sh"]:
        device_name = name+".sh" if script=="system.sh" else script
        require(digest(HERE/script)==measured.get(device_name), f"board script {script}")
    indices = [f for f in measured if f.endswith(".a7q4c.sums")]
    require(len(indices)==1 and measured[indices[0]]==index_hash, "board index mismatch")
    model = indices[0][:-5]
    sizes = {f:int(n) for n,f in re.findall(r"^(\d+) (/.+)$",text,re.M)}
    require(sizes=={model:278344704,indices[0]:3649504,model[:-1]:309069824},
            "model or checksum table size")


def restart(root,runner_hash,index_hash):
    raw = root/"board"
    initial = (raw/"system2.console").read_text().splitlines()
    trace = raw/"restart.console"
    current = trace.read_text().splitlines()
    require((raw/"restart.rc").read_text().strip()=="0" and
            re.fullmatch(r"archive=a7bench\.[a-zA-Z0-9]{6}\.records",current[0]),"backup startup")
    mark = runner_hash+"  runner"
    require(current[4].startswith("session=restart epoch=") and
            current[5:current.index(mark)]==initial[1:initial.index(mark)],
            "different board environment after restart")
    recorded = {file:d for d,file in hashes(trace)}
    for script in NAMES:
        require(recorded[script]==identity(script),f"staged driver {script}")
    require(recorded["runner"]==runner_hash and
            [d for file,d in recorded.items() if file.endswith(".a7q4c.sums")]==[index_hash],
            "post-restart build or model index")
    previous = raw/"interrupted"
    files = hashes(previous/"outputs.sha256")
    require(sorted(f for _,f in files)==["extra-x1-chunk.txt","extra-x1-first.txt"],
            "interrupted output inventory")
    tiles = tiles_from(root/"tiles.csv")
    for expected,filename in files:
        path = previous/filename
        require(digest(path)==expected,"interrupted record checksum")
        examine(path,tiles,root/"host")
    print("Verified recovered records separately, identical environment and seven staged drivers")


def sd_proof(root,runner_hash):
    raw = root/"board"
    resumed = (raw/"resume").is_dir()
    session = raw/"resume" if resumed else raw
    trace = session/"sd.console"
    require((session/"sd.rc").read_text().strip()=="0","SD check failed")
    require(hashes(trace)==[(digest(HERE/"sd-proof.sh"),"sd-proof.sh")],"SD proof script")
    text = trace.read_text()
    require(text.splitlines()[0]==(session/"restart.console").read_text().splitlines()[0],"SD directory")
    expected = {name:identity(name) for name in NAMES}
    expected["runner"] = runner_hash
    primary=inventory.primary_only(root)
    if not primary:
        cross = {file:d for d,file in hashes(root/"slots"/"validation"/"build.txt")}
        expected["slot-probe"] = cross["/binout/slot-probe"]
    if resumed:
        old_session(raw)
        print("Verified 63 files read back after reboot, including all four h1 and h2 measurements")
    labels = ("restart","deep") if resumed else ("restart","extra","matched","sustain","deep")
    if not primary:
        labels+=("slots",)
    for name in labels:
        folder = (root/"slots"/"board") if name=="slots" else session
        logs = [raw/f for f in NEW] if resumed and name=="deep" else folder.glob(name+"-*.txt")
        paths = [folder/(name+".console"),folder/(name+".rc"),*logs]
        expected.update({p.name:digest(p) for p in paths})
    entries = extract(text,"stored")
    summary = one(text,"proof")
    require(int(summary["count"])==len(entries)==len(expected) and summary["failed"]=="0",
            "incomplete SD proof")
    require(all(r["matched"]=="1" and 1<=int(r["attempts"])<=5 for r in entries),
            "SD comparison failed")
    require({r["file"]:r["sha256"] for r in entries}==expected,"SD vs archive hash")
    print(f"Verified {len(entries)} files read back from SD against archived data and build hashes")


def board(root, temp, inputs, *, partial=False):
    raw = root/"board"
    cross = {file:d for d,file in hashes(root/"quality"/"raw"/"cross.txt")}
    environment(raw,cross["/out/a7-qwen"],inputs[2])
    restart(root,cross["/out/a7-qwen"],inputs[2])
    suites = ("core","extra","matched") if partial else tuple(SUITES)
    for name in ["prepare",*suites,*SUSTAIN]:
        resumed = name=="deep" and (raw/"resume").is_dir()
        session = raw/"resume" if resumed else raw
        require((session/(name+".rc")).read_text().strip()=="0", f"{name}: failed job")
        path = session/(name+".console")
        measured = {file:d for d,file in hashes(path)}
        require(measured["runner"]==cross["/out/a7-qwen"], f"{name}: build differs")
        if name=="deep":
            require([d for d,f in hashes(path) if f=="deep.sh"]==[identity("deep.sh")]*(1 if resumed else 3),
                    "deep board script")
        if name=="prepare":
            require("layout_created bytes=277857984 verified_tiles=603" in path.read_text(),
                    "board layout incomplete")
    run(HERE/"analyze.py",raw,temp,"--suite",*suites,"--repeats","3")
    run(HERE/"detail.py",root,"--out",temp)
    compare(temp,root,["runs","medians","placement","phases","layers","recoveries"])
    extended = temp/"sustained"
    run(HERE/"analyze.py",raw,extended,"--suite",*SUSTAIN,"--repeats","4")
    run(HERE/"detail.py",root,"--out",extended)
    compare(extended,root/"sustained",["runs","medians","placement","phases","layers","recoveries"])
    shutil.copyfile(root/"tiles.csv",temp/"tiles.csv")
    effects(temp,temp/"analysis")
    compare(temp/"analysis",root/"analysis",TABLES)
    audit = HERE.parent/"slots"/"audit.py"
    if partial:
        checkpoint.build(root,temp/"checkpoint")
        compare(temp/"checkpoint",root/"checkpoint",checkpoint.TABLES)
        run(audit,root,"--out",temp/"slots","--calibration-only")
        compare(temp/"slots",root/"slots",["core-offsets"])
        print("Local checkpoint only. No completed deep suite, A7 slot results or SD readback claimed.")
    else:
        primary=inventory.primary_only(root)
        if primary:
            require((raw/"resume").is_dir(),"missing resumed session")
            session=raw/"resume"
            for label,size in (("deep",2),("restart",1)):
                fragments=list((session/"prefixes"/label).glob("*.partial"))
                complete=(session/(label+".console")).read_bytes()
                require(len(fragments)==size and
                        all(digest(f)==f.stem and 0<f.stat().st_size<len(complete)
                            and complete.startswith(f.read_bytes()) for f in fragments),
                        "mismatched resumed console prefix "+label)
            run(audit,root,"--out",temp/"slots","--calibration-only")
            compare(temp/"slots",root/"slots",["core-offsets"])
            run(HERE.parent/"planner"/"solve.py","--root",root,"--verify")
            run(HERE.parent/"planner"/"calc.py","--root",root,"--verify")
            run(HERE.parent/"planner"/"check_output.py","--root",root)
            run(HERE.parent/"planner"/"limits.py","--root",root,"--verify")
            run(HERE.parent/"planner"/"width.py","--root",root,"--verify")
            run(HERE.parent/"planner"/"boundary.py","--root",root)
        else:
            run(audit,root,"--out",temp/"slots")
            compare(temp/"slots",root/"slots",["core-offsets","runs","summary","differences","exposure"])
        sd_proof(root,cross["/out/a7-qwen"])
        if (raw/"resume").is_dir():
            inventory.build(root,temp)
            compare(temp,root,["index","coverage"])
            # The historical copy is independently verifiable even in an offline export.
            checkpoint.original(root,temp/"dec27")
        if (root/"kv-index").is_dir():
            run(HERE.parent/"kv"/"verify_kv.py",root)
    require(render(root).encode()==(root/"report.html").read_bytes(),"report differs from data")


def verify(root,args):
    seal = root/("CHECKPOINT.sha256" if args.checkpoint else "SHA256SUMS")
    expected = manifest(root,seal.name)
    if not args.write_manifest:
        require(seal.read_text()==expected, "missing, extra or changed archive file")
    with TemporaryDirectory() as location:
        temp = Path(location)
        inputs = offline(root,temp)
        board(root,temp,inputs,partial=args.checkpoint)
        if args.trace is not None:
            check_trace(root,args.trace)
    require(manifest(root,seal.name)==expected,"archive changed during verification")
    if args.write_manifest:
        with seal.open("x") as out:
            out.write(expected)
    print(f"Verified {len(expected.splitlines())} SHA-256 entries and all derived CSVs")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--checkpoint",action="store_true",
                   help="verify the separate Dec 27 offline checkpoint, not a completed board campaign")
    p.add_argument("--trace",type=Path,help="also check a separate uncompressed RV32 math calls.bin")
    p.add_argument("--write-manifest",action="store_true",help="seal a fresh, fully verified result tree")
    args = p.parse_args()
    root = args.root.resolve()
    if not args.checkpoint and not args.write_manifest and not (root/"SHA256SUMS").exists():
        p.error("No final manifest. Add --checkpoint to verify the historical 67 runs.")
    if args.checkpoint and (root/"board"/"resume").is_dir():
        if args.write_manifest:
            p.error("The previous checkpoint is immutable")
        with TemporaryDirectory() as workspace:
            verify(checkpoint.original(root,Path(workspace)/"previous"),args)
    else:
        verify(root,args)


if __name__ == "__main__":
    main()
