#!/usr/bin/env python3
"""Extract the original and grouped attention sweeps into four timed kernels."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def generate():
    body=(HERE.parents[1]/"run.c").read_text()
    body=body[body.index("static void attention("):body.index("static void classify(")]
    base="""static void heads_f32(Runner *r, unsigned layer, unsigned n) {
    Batch *b = &r->batch;
    unsigned token = 0, position = n-1;
"""
    base+=body[body.index("    for (unsigned head = 0; head < A7_HEADS;"):
               body.index("        for (unsigned j = 0; j < A7_HEAD; ++j)\n            q[j] +=")]
    base+=body[body.index("        float maximum = -INFINITY;"):]
    text=(HERE/"shadow.h").read_text()
    group=text[text.index("static void grouped("):text.index("/* Rebuild")]
    group=group.replace("static void grouped(","static void group_f32(")
    group="\n".join(line for line in group.splitlines() if "memcmp(check" not in line
                    and "verified +=" not in line)+"\n"
    plain=base+group
    compact=plain.replace("_f32(", "_b16(")
    compact=compact.replace("unsigned n) {","unsigned n) {\n    float line[A7_HEAD];")
    for kind in (0,1):
        compact=compact.replace(f"kv_row(r, layer, p, {kind}) + kv_offset",
                                f"unpack(layer,p,{kind},kv_offset,line)")
        for s in (" ", ""):
            key=f"kv_row(r,{s}layer,{s}p,{s}{kind})+h*A7_HEAD"
            compact=compact.replace(key,f"unpack(layer,p,{kind},h*A7_HEAD,line)")
    if "kv_row(" in compact or plain.count("kv_row(")!=4 or compact.count("unpack(")!=4:
        raise ValueError("runner loop changed")
    return plain+compact


if __name__=="__main__":
    with Path(sys.argv[1]).open("x") as f:
        f.write(generate())
