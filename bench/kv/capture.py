#!/usr/bin/env python3
"""Run the stock host B6 and a temporary trace build on exactly the same input IDs."""
from argparse import ArgumentParser
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from inputs import CASES, DECODE
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/"memory"))
from host import digest, signature

FLAGS = ["-O3", "-Wall", "-Wextra", "-Werror", "-I.", "-pthread"]
ARGS = ["--policy", "B6", "--profile", "--ctx", "1024", "--batch", "8", "--new",
        str(DECODE+1), "--cache-mib", "64", "--pool-kib", "65536", "--tile-kib",
        "512", "--budget-mib", "80"]
SOURCES = "run.c stream.c layout.c compact.c compact.h model.h kernel.h profile.h stream.h weights-check.h".split()


def patch(text, a, b):
    if text.count(a) != 1:
        raise ValueError(f"unexpected runner version at {a}")
    return text.replace(a, b)


def instrument():
    src = (ROOT/"run.c").read_text()
    src = patch(src, "static void attention(", """
static FILE *trace;
static unsigned prefix;
static void emit(const float *x, unsigned n) {
    if (fwrite(x, sizeof(*x), n, trace) != n)
        fail("trace write");
}

static void attention(""")
    src = patch(src, "    unsigned token = 0;", """    prefix = prompt;
    trace = fopen("state.f32", "wbx");
    if (!trace) fail("trace open");
    unsigned token = 0;""")
    src = patch(src, "cleanup:\n", """    if (fclose(trace)) fail("trace close");
cleanup:
""")
    src = patch(src, "    for (unsigned head = 0; head < A7_HEADS; ++head) {", """
    emit(key, A7_KV);
    emit(value, A7_KV);
    for (unsigned head = 0; head < A7_HEADS; ++head) {""")
    # Exact host scores before expf and the native result after aggregation.
    src = patch(src, "        float total = 0.0f;", """
        if (position >= prefix) {
            emit(q, A7_HEAD);
            emit(r->scores, position+1);
        }
        float total = 0.0f;""")
    src = patch(src, "        }\n    }\n}\n\nstatic void classify", """        }
        if (position >= prefix) emit(out, A7_HEAD);
    }
}

static void classify""")
    return src


def compile_one(src, exe):
    env = os.environ.copy()
    if sys.platform == "darwin" and not env.get("SDKROOT"):
        env["SDKROOT"] = subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    subprocess.run(["cc", *FLAGS, "-o", exe, src, "stream.c", "layout.c", "compact.c", "-lm"],
                   cwd=ROOT, check=True, env=env)


def run(exe, model, ids, path, job):
    with path.open("xb") as fp:
        subprocess.run([str(exe), *ARGS, str(model), *map(str, ids)], cwd=job, stdout=fp,
                       stderr=subprocess.STDOUT, check=True, timeout=3600)
    return signature(path.read_text())


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--case", choices=list(CASES), action="append")
    args = p.parse_args()
    folder, model = args.dest.resolve(), args.model.resolve()
    sums = Path(str(model)+".sums")
    folder.mkdir(parents=True, exist_ok=False)
    raw = folder/"raw"
    raw.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        source, native, trace = t/"trace.c", t/"native", t/"capture"
        source.write_text(instrument())
        compile_one("run.c", native)
        compile_one(source, trace)
        version = subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]
        (raw/"build.txt").write_text(
            f"{platform.system()} {platform.machine()} {version}\n"
            + " ".join(FLAGS)+"\n"+" ".join(ARGS)+"\n"
            + "".join(f"{digest(item)}  {item.name}\n" for item in
                      [*(ROOT/f for f in SOURCES), model, sums, Path(__file__), source, native, trace]))
        for name in args.case or CASES:
            job = raw/name
            job.mkdir()
            shutil.copyfile(args.inputs/(name+".txt"), job/"prompt.txt")
            ids = list(map(int, (job/"prompt.txt").read_text().split()))
            if len(ids) != CASES[name] or min(ids)<0 or max(ids)>=151936:
                raise ValueError(name)
            outputs = []
            for app in (trace, native):
                print(name, app.name, flush=True)
                outputs.append(run(app, model, ids, job/(app.name+".txt"), folder))
                if app == trace:
                    payload = folder/(name+".f32")
                    os.rename(folder/"state.f32", payload)
                    (job/"state.sha256").write_text(f"{digest(payload)}  {payload.name}\n")
            if outputs[0] != outputs[1] or len(outputs[0][0])!=len(outputs[0][1]) or not outputs[0][1]:
                raise ValueError(f"{name}: observer changed dense output")
            print(name, len(outputs[0][1]), "matching logit checksums and top fives", flush=True)


if __name__ == "__main__":
    main()
