#!/usr/bin/env python3
"""Reconcile the C runner's placement and every reported A7 recovery against raw rows."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
import csv
import re
from analyze import extract, fields, one, read_case, require, write_table


def tiles_from(path):
    with path.open() as f:
        tiles = [{k: (v if k=="field" else int(v)) for k,v in t.items()} for t in csv.DictReader(f)]
    require(len(tiles)==603 and [t["tile"] for t in tiles]==list(range(603)), "tile sequence")
    require(sum(t["bytes"] for t in tiles)==277853184, "model payload")
    require(sum(t["bytes"] for t in tiles if not t["layer"])==76575744, "tied classifier")
    for k in ["prefix_at","balanced_at","shared_at"]:
        cached = sorted((t for t in tiles if t[k]>=0),key=lambda t:t[k])
        require(len(cached)==151 and sum(t["bytes"] for t in cached)==66731328, "placement size")
        require(all(t["layer"] for t in cached), "classifier should stream")
        require(Counter(t["bytes"] for t in cached)==Counter(t["bytes"] for t in tiles[:151]),
                "different tile sizes")
        if k!="prefix_at":
            require(all(x[k]+x["bytes"]==y[k] for x,y in zip(cached,cached[1:])), "cache holes")
    require(all((t["balanced_at"]>=0)==(t["shared_at"]>=0) for t in tiles),"B4 vs B6")
    require(all(t["packed_offset"]==t["balanced_at"]+4096 for t in tiles if t["balanced_at"]>=0),
            "packed resident region")
    require(max(t["packed_offset"]+t["bytes"] for t in tiles)==277857984, "sidecar size")
    for k in ("fixed40_at","paged40_at"):
        require(sum(t["bytes"] for t in tiles if t[k]>=0)==41571648, "40 MiB plan")
    require(all((t["fixed40_at"]>=0)==(t["paged40_at"]>=0) for t in tiles), "40 MiB membership")
    return tiles


def placement(tiles):
    info = []
    for policy in ["B0","B1","B2","B3","B4","B5","B6"]:
        addr = "packed_offset" if policy=="B5" else "offset"
        key = {"B3":"prefix_at","B4":"balanced_at","B5":"balanced_at","B6":"shared_at"}.get(policy)
        active = [t for t in tiles if key is None or t[key]<0]
        segments = 1+sum(t[addr]+t["bytes"]!=u[addr] for t,u in zip(active,active[1:]))
        layers = [sum(t["bytes"] for t in active if t["layer"]==l) for l in range(1,25)]
        info.append(dict(policy=policy,miss_tiles=len(active),file_segments=segments,
                         matrix_bytes=sum(t["bytes"] for t in active),min_layer_bytes=min(layers),
                         max_layer_bytes=max(layers),vocab_bytes=sum(t["bytes"] for t in active if not t["layer"])))
    require(info[5]["file_segments"]==1, "expected contiguous B5 misses")
    return info


def phase_plan(tiles,policy,classification,cached,fill_now,tag):
    miss = 0
    plan = {}
    key = {"B3":"prefix_at","B4":"balanced_at","B5":"balanced_at","B6":"shared_at"}.get(policy)
    if tag in {"wide4","wide6c","deep4"}:
        key = "paged40_at" if tag=="wide6c" else "fixed40_at"
    for t in tiles:
        if not classification and t["layer"]==0:
            break
        resident = key is not None and t[key]>=0
        if policy=="B6" and resident:
            resident = t[key]+t["bytes"]<=cached
        read = fill_now or not resident
        slot = miss%2 if read and policy not in {"B0","B1"} else -1
        src = "cache" if resident else ("mmap" if policy=="B0" else "read")
        plan[t["offset"]] = (t,slot,src,not read)
        miss += read
    return plan


def compare_host(host,tag,signature):
    if tag.startswith("seq"):
        # Use the no-cache reference executed by the same target ELF. Native
        # libm builds can agree on all greedy IDs but differ on lower logits.
        host,name = host.parent/"oracle","seq1"
    else:
        name = {"long6first":"long6-first","first":"B3-first","chunk":"B3-chunk"}.get(tag,tag)
    if tag.startswith("wide"):
        host = host.parent/"matched-host"
    if tag.startswith("deep"):
        host,name = host.parent/"deep-reference","ref-h1-"+tag
    text = (host/(name+".txt")).read_text()
    tokens = tuple(re.findall(r"^TOKEN .+$",text,re.M))
    logits = tuple(re.findall(r" logits=([a-f0-9]+)",text))
    require(signature==(tokens,logits), f"{tag}: different host tokens, top five or full-logit checksum")


def examine(path,tiles,host):
    row,(_,signature) = read_case(path)
    tag,policy = row["tag"],row["policy"]
    compare_host(host,tag,signature)
    text = path.read_text()
    plan = one(text,"plan")
    static_kv = int(one(text,"ready")["context"])*24576
    layers = [line.split()[2:] for line in text.splitlines() if line.startswith("layers_s ")]
    phases = extract(text,"prefill")+extract(text,"decode")
    traffic = extract(text,"traffic")
    snapshots = extract(text,"snapshot")[1:]
    require(len(layers)==len(phases), "layer timing count")
    attempts = []
    current = []
    for line in text.splitlines():
        if line.startswith("retrying weight tile at offset "):
            current.append((int(line.split()[-1]),[]))
        if line.startswith("retry_row "):
            current[-1][1].append(fields(line))
        if line.startswith(("prefill ","decode ")):
            attempts.append(current)
            current = []
    require(not current and len(attempts)==len(phases),"unassociated recovery")
    errors, details, layer_rows = [],[],[]
    for i,(phase,t,events,timing) in enumerate(zip(phases,traffic,attempts,layers)):
        pos = int(phase["pos"])
        expect = phase_plan(tiles,policy,"logits" in t,int(t["cached"]),i==0 and plan["fill"]=="first",tag)
        require(sum(q[0]["bytes"] for q in expect.values() if q[3])==int(t["hit_bytes"]),"plan hit bytes")
        require(sum(q[0]["bytes"] for q in expect.values() if not q[3])==
                int(t["read_bytes"])+int(t["mapped_bytes"]),"miss bytes")
        require(len(timing)==24,"expected 24 layer times")
        for l,seconds in enumerate(timing,1):
            access = sum(q[0]["bytes"] for q in expect.values() if q[0]["layer"]==l and not q[3])
            layer_rows.append(dict(file=path.name,tag=tag,pos=pos,layer=l,elapsed_s=seconds,
                                   nonresident_bytes=access))
        for offset,failed in events:
            tile,slot,src,hit = expect[offset]
            physical = tile["packed_offset" if policy=="B5" else "offset"]
            stride = tile["bytes"]//tile["rows"]
            for e in failed:
                which = int(e["row"])-tile["row"]
                require(0<=which<tile["rows"] and e["from"]==src and int(e["slot"])==slot,
                        f"{path}: wrong recovery slot or row")
                require(offset+which*stride==int(e["canonical"]) and physical+which*stride==int(e["physical"]),
                        f"{path}: recovery offset")
                errors.append(dict(file=path.name,tag=tag,pos=pos,tile=tile["tile"],layer=tile["layer"],
                                   field=tile["field"],row=e["row"],source=src,slot=slot,cache_hit=int(hit),
                                   canonical=e["canonical"],physical=e["physical"],stride=stride))
        count = sum(len(v) for _,v in events)
        require(count<=int(phase["retries"]) and int(phase["fallback_rows"])<=count,"retry counts")
        before,after = snapshots[i:i+2]
        def delta(k):
            return int(after[k])-int(before[k])
        layer_time = [float(s) for s in timing]
        details.append(dict(file=path.name,tag=tag,phase=after["phase"],pos=pos,
                            input=phase["input"],elapsed=phase["elapsed"],read_s=phase["read_s"],
                            wait_s=phase["wait_s"],check_s=t["check_s"],matvec_s=phase["matvec_s"],
                            vocab_s=t.get("vocab_s",""),read_bytes=t["read_bytes"],mapped_bytes=t["mapped_bytes"],
                            hit_bytes=t["hit_bytes"],cached_bytes=t["cached"],
                            kv_pool=t["kv_pool"],kv_used=t["kv_used"],
                            kv_reserved_bytes=t["kv_pool"] if policy=="B6" else static_kv,
                            evicted=t["evicted"],mmc_mib=delta("mmc_sectors")/2048,mmc_reads=delta("mmc_reads"),
                            mmc_write_mib=delta("mmc_written")/2048,rss_kib=after["VmRSS"],
                            anon_kib=after["RssAnon"],file_kib=after["RssFile"],pte_kib=after["VmPTE"],
                            major_faults=delta("pgmajfault"),direct=delta("pgsteal_direct"),
                            background=delta("pgsteal_kswapd"),swap_in=delta("pswpin"),swap_out=delta("pswpout"),
                            direct_scan=delta("pgscan_direct"),background_scan=delta("pgscan_kswapd"),
                            file_refaults=delta("workingset_refault_file"),
                            vm_swap_kib=after["VmSwap"],available_kib=after["MemAvailable"],
                            zram_orig_delta=delta("zram_orig"),zram_compr_delta=delta("zram_compr"),
                            zram_used_delta=delta("zram_used"),
                            retry_tiles=len(events),retry_rows=count,retries=phase["retries"],
                            fallback_rows=phase["fallback_rows"],logits=t.get("logits",""),
                            layer_min_s=min(layer_time),layer_max_s=max(layer_time),layer_median_s=median(layer_time)))
    return details,errors,layer_rows


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="directory containing tiles.csv, board, host and runs.csv")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    out = a.out or a.root
    tiles = tiles_from(a.root/"tiles.csv")
    with (out/"runs.csv").open() as f:
        runs = list(csv.DictReader(f))
    phases, rows, layer = [],[],[]
    for run in runs:
        d,e,l = examine(a.root/"board"/run["file"],tiles,a.root/"host")
        phases.extend(d)
        rows.extend(e)
        layer.extend(l)
    require(len(layer)==len(phases)*24, "missing layers")
    write_table(out/"placement.csv",placement(tiles))
    write_table(out/"phases.csv",phases)
    write_table(out/"layers.csv",layer)
    if rows:
        write_table(out/"recoveries.csv",rows)
    print(f"Reference logits and physical offsets verified for {len(runs)} runs, "
          f"{len(phases)} phases, {len(rows)} suspect rows")


if __name__=="__main__":
    main()
