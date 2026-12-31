#!/usr/bin/env python3
"""Make a separate diagnostic source tree. Never modify the measured engine."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ("run.c", "layout.c", "stream.c", "compact.c", "compact.h", "stream.h",
         "kernel.h", "model.h", "profile.h", "weights-check.h")


def edit(path, substitutions):
    text = path.read_text()
    for before,after in substitutions:
        if text.count(before)!=1:
            raise ValueError(f"{path.name}: changed source near {before!r}")
        text = text.replace(before,after)
    path.write_text(text)


def stage(target):
    target.mkdir(parents=True,exist_ok=False)
    for name in FILES:
        shutil.copyfile(ROOT/name,target/name)
    shutil.copyfile(HERE/"probe.h",target/"probe.h")
    edit(target/"run.c", [
        ("unsigned buffers = plan->policy == A7_MAP ? 1 : (async ? 3 : 2);",
         "unsigned buffers = 3; /* two live slots plus a recovery tile */"),
    ])
    edit(target/"layout.c", [
        ("    if (p->policy == A7_MAP) {",
         '    if (p->policy != A7_SYNC && p->policy != A7_PREFETCH)\n'
         '        fail("slot experiment supports only B1 or B2");\n'
         '    if (p->policy == A7_MAP) {'),
        ("    if (s->async)\n        s->slots[1].data = space(s->tile_bytes);",
         "    s->slots[1].data = space(s->tile_bytes);\n"
         "    for (unsigned k = 0; k < 2; ++k) {\n"
         "        volatile uint8_t *p = s->slots[k].data;\n"
         "        for (unsigned off = 0; off < s->tile_bytes; off += A7_PAGE)\n"
         "            p[off] = 0;\n"
         "    }"),
    ])
    edit(target/"stream.c", [
        ("void a7_stream_start(Stream *s, unsigned end)\n{",
         "static void recover_row(Stream *, void *, const Tile *, unsigned, WeightSum);\n"
         '#include "probe.h"\n\n'
         "void a7_stream_start(Stream *s, unsigned end)\n{\n    probe_start(s, end);"),
        ("void *dst = destination(s, tile, &s->slots[0]);",
         "void *dst = destination(s, tile, &s->slots[slot_for(index)]);"),
        ("    double checked = a7_time();", "    probe_take(s, index, data);\n    double checked = a7_time();"),
        ("recover_row(s, row, tile, i, expected[i]);", "probe_recover(s, row, tile, i, expected[i]);"),
        ("    s->first_fill = 0;", "    probe_end(s);\n    s->first_fill = 0;"),
    ])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    stage(p.parse_args().target)
