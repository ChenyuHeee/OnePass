#!/usr/bin/env python3
"""Create a single traceable index without mixing diagnostic timings into performance results."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from analyze import extract, one, read_case, require, write_table
from effects import load
from host import digest
from resume import OLD, RECOVERED

METRICS = ("first_s","decode_s","total_s","peak_rss_mib","mmc_mib","evicted")
COUNTS = ("inputs","outputs","phases","decode_steps","suspect_rows","retries","fallback_rows","oom")
SUITE_SIZE = dict(core=21,extra=18,matched=9,sustain=16,deep=6,slots=16)
PRIMARY = {k:v for k,v in SUITE_SIZE.items() if k!="slots"}


def primary_only(root):
    """An explicit archive boundary. A partial diagnostic cannot count as an absent one."""
    scope=root/"board-scope.txt"
    if not scope.is_file():
        return False
    require(scope.read_text().splitlines()==["main=70 slots=0 isolated_attention=0"],"unknown board scope")
    for folder,allowed in (("slots",{"core-offsets.csv","validation"}),
                           ("kv-index/kernel",{"validation"})):
        require({p.name for p in (root/folder).iterdir() if p.name!=".DS_Store"}==allowed,
                "unexpected diagnostic files "+folder)
    require(not any((root/"board").glob("slots*")),"unexpected slot logs in main measurements")
    return True


def entry(root,path):
    name = path.name
    suite,rd,tag = path.stem.split("-")
    variant = suite=="slots"
    text = path.read_text()
    row,(inputs,signature) = read_case(path)
    case = one(text,"case")
    require(tag==case["variant" if variant else "tag"],"inventory filename "+name)
    session = 1 if suite=="core" else 3 if variant or (suite=="deep" and name not in OLD) else 2
    if suite=="deep":
        source = ("board/resume/readback-1.sha256" if name==RECOVERED else
                  "checkpoint/raw/deep-console-2.partial" if name in OLD else "board/resume/deep.console")
    else:
        source = str(path.parent.relative_to(root)/(suite+".console"))
    checksum = digest(path)
    require(checksum+"  "+name in (root/source).read_text().splitlines(),"unbound log "+name)
    return dict(suite=suite,round=rd,tag=tag,program="slot-probe" if variant else "a7-qwen",
                session=session,policy=row["policy"],start_epoch=int(case["epoch"]),
                end_epoch=int(one(text,"exit")["epoch"]),inputs=inputs,outputs=len(signature[0]),
                phases=len(extract(text,"traffic")),decode_steps=len(extract(text,"decode")),
                **{k:row[k] for k in METRICS},suspect_rows=len(extract(text,"retry_row")),
                **{k:row[k] for k in ("retries","fallback_rows","oom")},
                file=path.relative_to(root).as_posix(),sha256=checksum,evidence=source)


def check_previous(root,items):
    previous = load(root/"checkpoint"/"index.csv")
    lookup = {r["file"]:r for r in items}
    require(len(lookup)==len(items),"repeated measurements")
    require(len({r["file"] for r in previous})==len(previous)==67,"earlier inventory")
    for row in previous:
        current = lookup[row["file"]]
        require(all(str(current[k])==val for k,val in row.items() if k!="status"),
                "changed checkpoint observation "+row["file"])


def coverage(items,primary=False):
    suites=PRIMARY if primary else SUITE_SIZE
    require(Counter(r["suite"] for r in items)==suites,
            "expected 70 primary runs" if primary else "expected 70 primary and 16 diagnostic runs")
    require(Counter(r["session"] for r in items)=={1:21,2:47,3:2 if primary else 18},"sessions")
    require(all(r["start_epoch"]<r["end_epoch"] for r in items),"invalid start or exit")
    require(all(a["end_epoch"]<=b["start_epoch"] for a,b in zip(items,items[1:])),"concurrent trials")
    rows = []
    for suite in suites:
        group = [r for r in items if r["suite"]==suite]
        group_counts = Counter(r["round"] for r in group)
        repeat = 4 if suite in {"sustain","slots"} else 3
        require(len(group_counts)==repeat and len(set(group_counts.values()))==1,"uneven coverage")
        require(all(len({r["session"] for r in group if r["round"]==rd})==1 for rd in group_counts),
                "pair spans reboots")
        rows.append(dict(suite=suite,program=group[0]["program"],completed=len(group),rounds=repeat,
                         **{k:sum(int(r[k]) for r in group) for k in COUNTS}))
    return rows


def build(root,out):
    primary=primary_only(root)
    paths = [p for suite in SUITE_SIZE for p in
             ((root/"slots" if suite=="slots" else root)/"board").glob(suite+"-*.txt")]
    items = sorted((entry(root,p) for p in paths),key=lambda r:r["start_epoch"])
    check_previous(root,items)
    groups = coverage(items,primary)
    out.mkdir(parents=True,exist_ok=True)
    write_table(out/"index.csv",items)
    write_table(out/"coverage.csv",groups)
    print(f"Verified {len(items)} archived runs including all 67 previously indexed measurements. "
          "No timed overlap or pair crossing reboots.")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    build(args.root,args.out or args.root)
