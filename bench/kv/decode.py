#!/usr/bin/env python3
"""Run fresh host processes for decoder comparisons using identical frozen B6 prefixes."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import tempfile

from capture import ARGS, HERE, ROOT, compile_one, digest, patch, signature
from inputs import CASES, DECODE


def treatments(name):
    k = {"story":4, "ledger":16, "register":64, "voyage":64}[name]
    return [("dense",4*k,k), ("grouped",4*k,k), ("oracle",4*k,k), ("rows",4*k,k),
            ("rows",2*k,k), ("shared",4*k,k), ("rows",4*k,2*k), ("shared",4*k,2*k)]


def source():
    src = (ROOT/"run.c").read_text()
    src = patch(src, "static void attention(", '#include "bench/kv/shadow.h"\n\nstatic void attention(')
    src = patch(src, "            r->scores[p] = score;", """            r->scores[p] = score;
            exact[head][p] = score;""")
    src = patch(src, "        prepare(b, A7_DIM, b->att, count);",
                """        if (count != 1) fail("only single-token replay");
        replace_attention(r, layer, position+1);
        prepare(b, A7_DIM, b->att, count);""")
    src = patch(src, "            if (r->profile) {", """            vocabulary[tile->row+row] = value;
            if (r->profile) {""")
    start, end = src.index("    unsigned token = 0;"), src.index("cleanup:\n")
    return src[:start]+r'''    restore(r,prompt);
    unsigned token=targets[0];
    for (unsigned j=1; j<=steps; ++j) {
        unsigned answer=forward(r, &token, prompt+j-1, 1, 1, "decode");
        printf("choice step=%u input=%u target=%u answer=%u nll=%.12f heads=%u\n",
               j,token,targets[j],answer,nll(r->top[0].logit,targets[j]),verified);
        if (free_run && (answer==A7_EOS || answer==A7_IM_END)) break;
        token=free_run ? answer : targets[j];
    }
'''+src[end:]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("states", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--case", choices=list(CASES), action="append")
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    model = a.model.resolve()
    for f in [model,Path(str(model)+".sums")]:
        if digest(f) not in (a.raw/"build.txt").read_text().split():
            raise ValueError("wrong weights or index")
    with tempfile.TemporaryDirectory() as temp:
        t = Path(temp)
        c, exe = t/"compare.c", t/"compare"
        c.write_text(source())
        compile_one(c, exe)
        (a.out/"inputs.sha256").write_text("".join(f"{digest(f)}  {f.name}\n" for f in
                                                    [Path(__file__), HERE/"shadow.h", c, exe]))
        for name in a.case or CASES:
            ids = (a.raw/name/"prompt.txt").read_text().split()
            raw = (a.raw/name/"native.txt").read_text()
            targets = re.findall("^TOKEN (\\d+) ", raw, re.M)
            steps = len(targets)-1
            if not 1 <= steps <= DECODE or len(ids)!=CASES[name]:
                raise ValueError(name)
            state = (a.states/(name+".f32")).resolve()
            if digest(state)!=(a.raw/name/"state.sha256").read_text().split()[0]:
                raise ValueError("wrong state")
            job = t/name
            job.mkdir()
            (job/"prefix.f32").symlink_to(state)
            (a.out/name).mkdir()
            for method, r, k in treatments(name):
                for greedy in (0, 1):
                    label = f"{method}-{r}-{k}-"+("free" if greedy else "forced")
                    title = f"{method} {r} {k} {steps} {greedy} "+" ".join(targets)+"\n"
                    proc = subprocess.run([exe, *ARGS, model, *ids], input=title, text=True, cwd=job,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
                    (a.out/name/(label+".txt")).write_text("request "+title+proc.stdout)
                    if proc.returncode:
                        raise ValueError(f"{label}: {proc.stdout[-450:]}")
                    answers = re.findall(" answer=(\\d+)", proc.stdout)
                    if method in ("dense","grouped") and (answers!=targets[1:] or
                            signature(proc.stdout)[1]!=signature(raw)[1][1:]):
                        raise ValueError(f"{name} {label} failed to reproduce native logits")
                    print(name, label, len(answers), sum(a==b for a,b in zip(answers,targets[1:])),
                          flush=True)


if __name__=="__main__":
    main()
