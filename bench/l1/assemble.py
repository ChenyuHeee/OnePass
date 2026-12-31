#!/usr/bin/env python3
"""Apply just the prefill loop change in a separate build directory. Keep the B release sealed."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIN = "4e488b2d1db15b0a438bf95adffe425611c767ed8391964ce8fb4642be6de833"
# The unchanged scalar tail handles both last t%4 inputs and all decode calls.
REPLACEMENT = """        const Batch *b = &r->batch;
        unsigned stride = count < 4 ? 4 : window_rows(groups);
        for (unsigned first=0; first<tile->rows; first+=stride) {
            unsigned end = first+stride < tile->rows ? first+stride : tile->rows;
            unsigned t = 0;
            for (; t+4<=count; t+=4) {
                float values[SHORT_ROWS][4];
                window4(values, blocks+first*groups, b->quant+t, groups, end-first,
                        b->scales+t, r->compact_q24);
                for (unsigned row=first; row<end; ++row)
                    for (unsigned j=0; j<4; ++j)
                        emit(how,rows,out,t+j,tile->row+row,values[row-first][j]);
            }
"""


def render():
    original = (ROOT / "onepass/main.c").read_bytes()
    if sha256(original).hexdigest() != PIN:
        raise ValueError("inspect a new base before rebuilding this experiment")
    engine = original.decode().replace('#include "dot4.h"', '#include "window.h"')
    start = engine.index("        for (unsigned first=0; first<tile->rows; first+=4)")
    end = engine.index("            for (; t<count; ++t)", start)
    return engine[:start] + REPLACEMENT + engine[end:]


def stage(path):
    path.mkdir(parents=True, exist_ok=False)
    paths = ("compact.c compact.h model.h kernel.h stream.c stream.h weights-check.h profile.h "
             "onepass/Makefile onepass/dot4.h onepass/dot4.S onepass/plan.c onepass/plan.h")
    (path / "onepass").mkdir()
    for name in paths.split():
        copyfile(ROOT / name, path / name)
    for name in ("window.h", "probe.c"):
        copyfile(HERE / name, path / "onepass" / name)
    (path / "onepass/main.c").write_text(render())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
