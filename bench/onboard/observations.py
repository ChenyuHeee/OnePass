#!/usr/bin/env python3
"""Associate saved external UART observations with board process intervals and MMC counters."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re
import review as r

RESULTS = r.RECORD.parent
RAW = r.RECORD/"raw/observations"
ENDPOINTS = {"initial-b6":"initial-B0", "combined-twin":"combined-I"}


def samples(base):
    """Only completed observe.py calls. Failed attempts or other commands are not in this set."""
    found = []
    for p in sorted(base.glob("*/*.txt")):
        stamp, label = p.stem.split("-",1)
        text = p.read_text()
        r.check(p.parent.name in ("before","after") and stamp.isdigit() and
                text.splitlines()[0]==stamp, "observation timestamp")
        mmc = [s.split() for s in text.splitlines() if re.fullmatch(r"\s*\d+(\s+\d+){10,}\s*",s)]
        r.check(len(mmc)<=1, "duplicate device sample")
        found.append(dict(file=p.relative_to(base).as_posix(),epoch=int(stamp),target=label,
                          sectors=int(mmc[0][2]) if mmc else None))
    found.sort(key=lambda x:x["epoch"])
    r.check(len(found)==len({p["epoch"] for p in found}),"ambiguous observations")
    return found


def phase_of(snaps, sector):
    # Timestamps alone cannot resolve a step boundary or the duration of a query.
    candidates = [b for a,b in zip(snaps,snaps[1:]) if int(a["mmc_sectors"])<sector<int(b["mmc_sectors"])]
    r.check(len(candidates)==1,"ambiguous step or no bracketing device counters")
    return candidates[0]


def audit(readings):
    windows, events, phases = [], [], []
    for file in RESULTS.glob("20261230-*/raw/*.txt"):
        text = file.read_text()
        if not text.startswith("case ") or not re.search(r"\nexit rc=0 epoch=\d+\n\Z",text):
            continue
        start,end = (int(r.single(text,k)["epoch"]) for k in ("case","exit"))
        inside = [p for p in readings if start<=p["epoch"]<end]
        snaps = r.fields(text,"snapshot")
        labels = []
        for reading in inside:
            if reading["sectors"] is None:
                labels.append("unknown")
            else:
                point = phase_of(snaps,reading["sectors"])
                labels.append(point["phase"]+"-"+point["pos"])
        windows.append(dict(log=file.stem,start_epoch=start,end_epoch=end,
                            saved_queries=len(inside),query_offsets_s=" ".join(str(p["epoch"]-start) for p in inside),
                            device_samples=" ".join(labels),sources=" ".join(p["file"] for p in inside)))
        if file.stem not in ENDPOINTS:
            continue
        run = ENDPOINTS[file.stem]
        seen = Counter()
        for p in inside:
            r.check(p["target"]==file.stem and p["sectors"] is not None,"no device sample for endpoint")
            step = phase_of(snaps,p["sectors"])
            seen[step["phase"],step["pos"]]+=1
            events.append(dict(run=run,source=p["file"],offset_s=p["epoch"]-start,mmc_sectors=p["sectors"],
                               step=step["phase"],pos=step["pos"]))
        for a,b in zip(snaps,snaps[1:]):
            phases.append(dict(run=run,step=b["phase"],pos=b["pos"],samples=seen[b["phase"],b["pos"]],
                               initial_sectors=a["mmc_sectors"],end_sectors=b["mmc_sectors"],
                               pswpout_delta=r.delta(a,b,"pswpout"),vm_swap_kib=b["VmSwap"],
                               refault_delta=r.delta(a,b,"workingset_refault_file")))
    windows.sort(key=lambda w:w["start_epoch"])
    r.check(all(p["end_epoch"]<=q["start_epoch"] for p,q in zip(windows,windows[1:])),
            "overlapping process epochs")
    r.check({p["run"] for p in phases}==set(ENDPOINTS.values()),"both endpoints required")
    return windows, sorted(events,key=lambda p:p["source"]), sorted(phases,key=lambda p:int(p["initial_sectors"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--emit",action="store_true")
    parser.add_argument("--available",action="store_true")
    parser.add_argument("--artifacts",type=Path)
    args = parser.parse_args()
    recordings = samples(RAW)
    if args.artifacts:
        folder = args.artifacts/"observations"
        r.check(samples(folder)==recordings and
                all((folder/p["file"]).read_bytes()==(RAW/p["file"]).read_bytes() for p in recordings),
                "host observations differ")
    jobs, events, phases = audit(recordings)
    tables = {"query-events.csv":events,"query-phases.csv":phases}
    if not args.available:
        r.check({"cut-new","longer-lanes"}<={p["log"] for p in jobs}, "missing long requests")
        tables["query-runs.csv"] = jobs
    for name,rows in tables.items():
        dest = r.RECORD/name
        data = r.as_csv(rows).encode()
        if args.emit and not dest.exists():
            with dest.open("xb") as out:
                out.write(data)
        r.check(dest.read_bytes()==data, "observation summary "+name)
    print(f"Checked {len(recordings)} saved queries, {len(events)} endpoint samples and {len(jobs)} completed processes.")


if __name__=="__main__":
    main()
