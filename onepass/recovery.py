#!/usr/bin/env python3
"""Exercise a cached row, a streamed wide row and both sides of the head cut."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess

from replay import MODEL, NAMES, ROOT, args, check, control, digest, fields, onepass

CASE = "cut"
WIDE = "63507a8d08b0963a156fee8fb5c3729563ae01c1e0d5921ad0b2ceada7557984"
CLEAN = ROOT / "results/onepass/portable/x86_64/cut-b6.txt"


def locations():
    # Reconstruct compact file offsets independently of C tile placement.
    next_byte = 4096 + 2*(896 + 24*(3*896 + 2*128))
    offsets = {}
    for layer in range(24):
        for name, rows, stride in (
                ("q",896,504), ("k",128,504), ("v",128,504), ("o",896,504),
                ("gate",4864,504), ("up",4864,504), ("down",896,2736)):
            start = (next_byte + 4095) // 4096 * 4096
            offsets[layer,name] = start
            next_byte = start + rows*stride
    head = (next_byte + 4095) // 4096 * 4096
    check(head + 151936*504 == 278344704, "unexpected compact layout")
    return [offsets[0,"q"], offsets[0,"down"], head+1039*504, head+1040*504]


def arguments(backup):
    cmd = args(CASE,NAMES[0])
    return (["--fallback",backup] if backup else []) + ["--sums","clean.sums"] + cmd


def capture(dest, model, binary, original):
    check(digest(original)==WIDE, "original Q4 identity")
    model = model.resolve()
    check((digest(model), digest(Path(str(model)+".sums")))==MODEL, "clean model identity")
    dest.mkdir(parents=True,exist_ok=False)
    # Never inject into an input, hardlink or long-lived file.
    with TemporaryDirectory(dir=dest) as tmp:
        faulty = Path(tmp)/"copy"
        with model.open("rb") as src, faulty.open("xb") as dst:
            shutil.copyfileobj(src,dst)
        with faulty.open("r+b") as dst:
            for start in locations():
                dst.seek(start+4)  # First Q4 payload byte, after maximum and sum.
                byte = dst.read(1)[0]
                dst.seek(start+4)
                dst.write(bytes([byte ^ 1]))
        files = ((model,"clean"), (original.resolve(),"original"), (Path(str(model)+".sums"),"clean.sums"),
                 (binary,"engine"), (faulty,"model.a7q4c"), (Path(__file__),"recovery.py"))
        (dest/"inputs.sha256").write_text("".join(f"{digest(p)}  {name}\n" for p,name in files))
        names = {key:str(p) for p,key in files}
        for backup, name in (("", "abort"), ("clean", "repaired"), ("original", "expanded")):
            log = dest/(name+".txt")
            command = arguments(backup)
            with log.open("xb") as raw:
                raw.write(("args "+" ".join(command)+"\n").encode())
                raw.flush()
                result = subprocess.run([binary,*[names.get(k,k) for k in command]],
                                        stdout=raw,stderr=subprocess.STDOUT,timeout=1200)
                raw.write(f"exit rc={result.returncode}\n".encode())
        check(digest(model)==MODEL[0],"clean model changed")


def verify(dest, reference=CLEAN, expected_binary=None):
    src = {s[66:]:s[:64] for s in (dest/"inputs.sha256").read_text().splitlines()}
    check((src["clean"],src["clean.sums"])==MODEL and src["original"]==WIDE and
          src["model.a7q4c"]=="873e008a57bcedbb0aef7d92b40fb9f0e411a354155d71d0a0d07a5478846054" and
          digest(Path(__file__))==src["recovery.py"], "recovery inputs")
    if expected_binary:
        check(src["engine"]==expected_binary,"recovery executable")
    abort = (dest/"abort.txt").read_text()
    check(abort.splitlines()[0]=="args "+" ".join(arguments("")), "abort args")
    q, down, final, next_row = locations()
    check(f"unverified weight row at offset {q}\n" in abort and "weight row still disagrees" in abort
          and not fields(abort,"done") and not control(abort)[0] and abort.endswith("exit rc=1\n"),
          "must stop before generating with unverified data")
    for backup, name in (("clean","repaired"), ("original","expanded")):
        ok = (dest/(name+".txt")).read_text()
        check(ok.splitlines()[0]=="args "+" ".join(arguments(backup)), "repair args")
        verify_steps(ok,reference,q,down,final,next_row)
    return "Verified compact and original backups, 4/2/2 repairs, correct logits and fail-closed exit."


def verify_steps(ok,reference,q,down,final,next_row):
    onepass(ok,241,3)
    check(ok.endswith("exit rc=0\n") and control(ok)==control(reference.read_text())
          and all(len(x)==3 for x in control(ok)), "repaired logits")
    rows = fields(ok,"retry_row")
    expected = [q,down,final,next_row,down,next_row,down,next_row]
    check([int(r["physical"]) for r in rows]==expected and
          [int(r["canonical"]) for r in rows]==expected and
          [r["from"] for r in rows]==["cache"]+["read"]*7, "hot row retried or wrong repair")
    steps = fields(ok,"prefill")+fields(ok,"decode")
    check([(int(s["retries"]),int(s["fallback_rows"])) for s in steps]==[(8,4),(4,2),(4,2)],
          "retry pattern")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("dir",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--original",type=Path)
    cli.add_argument("--binary",type=Path,default=ROOT/"out/onepass/a7-qwen-onepass")
    cli.add_argument("--reference",type=Path,default=CLEAN)
    a=cli.parse_args()
    if a.model:
        if not a.original:
            cli.error("--model also needs --original")
        capture(a.dir,a.model,a.binary.resolve(),a.original)
    print(verify(a.dir,a.reference))
