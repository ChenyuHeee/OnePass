#!/usr/bin/env python3
"""Exercise both record formats and boundary configurations with the real weights."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import shlex
import subprocess

from host import digest,signature
from analyze import PROMPT,extract,one,require

CASES = [
    ("B0",2048,64,4,[]), ("B1",16,0,1,[]), ("B2",37,0,2,[]),
    ("B3",256,32,4,["--fill","chunk"]), ("B4",383,1,3,["--fill","first"]),
    ("B5",1024,40,4,["--fill","first"]), ("B6",32,0,4,["--pool-kib","96"])
]


def validate(folder,reference):
    expected = signature((reference/"legacy.txt").read_text())
    for fmt in ("compact36","original40"):
        for policy,tile,cache,batch,extra in CASES:
            log = (folder/f"{fmt}-{policy}.txt").read_text()
            ready,plan = one(log,"ready"),one(log,"plan")
            require(signature(log)==expected and one(log,"done")["generated"]=="3","output mismatch")
            require(plan["policy"]==policy and ready["format"]==fmt and
                    int(ready["tile_kib"])==tile and int(ready["batch"])==batch,"configuration")
            require(len(extract(log,"prefill"))==(2+batch-1)//batch,"prefill")
            require(int(plan["cache_payload"])<=cache*2**20,"weight limit")
            if policy=="B6":
                require(all(int(t["kv_pool"])==98304 and t["cached"]=="0" for t in extract(log,"traffic")),
                        "single-page pool")
        require("verified_tiles=" in (folder/f"{fmt}-pack.txt").read_text(),"layout")
        require("does not match" in (folder/f"{fmt}-mismatch.txt").read_text(),"layout format binding")
        require("File exists" in (folder/f"{fmt}-exists.txt").read_text(),"exclusive create")
    print("Both Q4 formats: 14 model runs, 2 sidecars and 4 negative layout tests passed")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("--bin",type=Path)
    p.add_argument("--compact",type=Path)
    p.add_argument("--original",type=Path)
    a = p.parse_args()
    if not any([a.bin,a.compact,a.original]):
        validate(a.output,a.reference)
        return
    require(all([a.bin,a.compact,a.original]),"provide --bin, --compact, --original together")
    out = a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    paths = {"a7-qwen":a.bin/"a7-qwen", "index":a.bin/"a7-check-weights",
             "compact36":a.compact,"original40":a.original,
             "compact36.sums":Path(str(a.compact)+".sums")}
    with TemporaryDirectory() as location:
        here = Path(location)
        for name,path in paths.items():
            (here/name).symlink_to(path.resolve())

        def run(label,cmd,rc=0):
            proc = subprocess.run(cmd,cwd=here,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  env={"LC_ALL":"C"},timeout=180)
            (out/(label+".txt")).write_bytes(proc.stdout)
            with (out/"commands.txt").open("a") as f:
                f.write(f"{label} rc={proc.returncode} {shlex.join(cmd)}\n")
            require(proc.returncode==rc,f"{label}: {proc.returncode}, {proc.stdout[-180:]!r}")

        run("index",["./index","original40","original40.sums"])
        (out/"inputs.sha256").write_text("".join(f"{digest(here/name)}  {name}\n"
                                                 for name in [*paths,"original40.sums"]))
        for fmt,spare in [("compact36","original40"),("original40","compact36")]:
            for policy,tile,cache,batch,extra in CASES:
                cmd = ["./a7-qwen","--profile","--policy",policy,"--tile-kib",str(tile),
                       "--cache-mib",str(cache),"--budget-mib","80","--ctx","16","--batch",str(batch)]
                if policy=="B5":
                    side = fmt+".a7layout"
                    create = cmd+["--make-layout",side,fmt]
                    run(fmt+"-pack",create)
                    run(fmt+"-exists",create,1)
                    cmd += ["--layout",side]
                    run(fmt+"-mismatch",cmd+[spare,*PROMPT[:2]],1)
                    (out/(fmt+"-layout.sha256")).write_text(f"{digest(here/side)}  {side}\n")
                run(fmt+"-"+policy,cmd+extra+["--fallback",spare,"--new","3",fmt,*PROMPT[:2]])
    validate(out,a.reference)


if __name__=="__main__":
    main()
