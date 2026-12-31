#!/usr/bin/env python3
"""Rebuild both production planners. Compare every ordered file interval with the size model."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess as sp
import sys
import geometry as g

HERE=Path(__file__).resolve().parent


def inspect(version, script):
    with TemporaryDirectory() as td:
        src=Path(td)/"src"
        sp.run([sys.executable,"-B",HERE.parent/script/"materialize.py",src],check=True)
        path=src/"onepass"
        env=os.environ.copy()
        if sys.platform=="darwin" and not env.get("SDKROOT"):
            env["SDKROOT"]=sp.check_output(["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
        exe=Path(td)/"walk"
        sp.run([env.get("CC","cc"),"-O2","-Wall","-Wextra","-Werror","-std=c11","-I",src,
                "-I",path,HERE/"walk.c",path/"plan.c","-o",exe],env=env,check=True)
        captured=defaultdict(list)
        for row in sp.check_output([exe],text=True).splitlines():
            p,pos,offset,size=map(int,row.split())
            captured[p,pos].append((offset,size))
        expected={}
        for p,count in ((64,2),(241,3),(512,2),(1023,2)):
            plan,steps=g.account(p,count)
            for step in steps:
                expected[p,step["pos"]]=list(g.read_ranges(plan,step,version=="F"))
        g.check(expected==captured,version+" ranges")
        print(version, sum(map(len,captured.values())), "ordered read intervals matched")


if __name__=="__main__":
    inspect("E","lanes")
    inspect("F","row")
