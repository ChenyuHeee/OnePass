"""Attribute 2/4 decode row failures to delivery slots using matrix and file offsets.

The same logical row can be examined in multiple steps. The unit here is a checked
row visit. The slot that delivers the completed row owns it, including a carried
prefix. This is a diagnostic analysis, independent of the speed selection.
"""
from bisect import bisect_right
from collections import Counter


def tiles(g, plan, step, mode):
    """Recreate read order without using the slot field or the observed file addresses."""
    hardware=g.estimate.g
    matrices={(m["layer"],m["matrix"]):m for m in hardware.tensors()}
    disk=[]
    for suffix in g.estimate.cold(plan,step):
        layer,name=suffix["layer"],suffix["tensor"]
        matrix=matrices[layer,name]
        stride=matrix["row_bytes"]
        first=suffix["first_byte"]
        stop=suffix["end_byte"]
        width=hardware.SLOT
        if mode=="stock":
            cursor=first
            width=width//stride*stride
        else:
            cursor=suffix["wire_start"]
        # A row ending exactly at the boundary belongs to the current slot.
        start=first
        while cursor<stop:
            boundary=min(cursor+width,stop)
            end=first+(boundary-first)//stride*stride
            g.check(start<end and -stride<start-cursor<512,"transfer cuts")
            disk.append(dict(slot=len(disk)%2,call=len(disk)+1,layer=layer,tensor=name,
                             matrix_start=matrix["file_offset"],stride=stride,wire_start=cursor,
                             wire_bytes=boundary-cursor,first=start,end=end,rows=(end-start)//stride))
            start,cursor=end,boundary
        g.check(start==stop,"matrix suffix not exhausted")
    if mode=="stock":
        g.check([(t["first"],t["end"]-t["first"]) for t in disk]==list(hardware.read_ranges(plan,step)),
                "stock transfer order")
    return disk


def replay(g, raw, key, n=2, outputs=4):
    plan,steps=g.account(n,outputs)
    case=g.r.single(raw,"case")
    mode=g.fields(raw,"reader")[1]["mode"]
    g.check(mode in ("stock","framed","direct") and case.get("reader",mode)==mode and
            case.get("key",key)==key,"reader or key")
    # Each decode's recovery lines follow the preceding output token.
    blocks=raw.split("\nTOKEN ")
    g.check(len(blocks)==outputs+1,"missing outputs")
    counts=[]
    events=[]
    for step,block in zip(steps[1:],blocks[1:-1],strict=True):
        pos=step["pos"]
        read=g.r.single(block,"reader")
        summary=g.r.single(block,"decode")
        traffic=g.r.single(block,"traffic")
        disk=tiles(g,plan,step,mode)
        g.check(int(read["pos"])==pos and read["mode"]==mode and len(disk)==int(read["calls"]) and
                sum(t["wire_bytes"] for t in disk)==int(read["issued_bytes"]) and
                sum(t["rows"]*t["stride"] for t in disk)==int(traffic["read_bytes"]) and
                sum(max(t["wire_start"]-t["first"],0) for t in disk)==int(read["bridge_bytes"]),
                "reconstructed slot totals")
        offsets=[t["first"] for t in disk]
        seen=Counter()
        for item in g.fields(block,"retry_row"):
            # Resident rows have no transfer. The first-fill phase is excluded.
            if item["from"]!="read":
                g.check(item["from"]=="cache" and item["slot"]=="-1","non-transfer origin")
                continue
            address=int(item["physical"])
            where=bisect_right(offsets,address)-1
            g.check(where>=0,"before first tile")
            t=disk[where]
            index=int(item["row"])
            g.check(address==int(item["canonical"])==t["matrix_start"]+index*t["stride"] and
                    t["first"]<=address<t["end"],"retry file position or row")
            g.check(t["slot"]==int(item["slot"]),"reported slot disagrees with transfer order")
            seen[t["slot"]]+=1
            events.append(dict(key=key,mode=mode,pos=pos,slot=t["slot"],call=t["call"],layer=t["layer"],
                               matrix=t["tensor"],row=index,stride=t["stride"],offset=address,
                               bytes_from_wire_start=address-t["wire_start"],
                               carried=int(address<t["wire_start"])))
        g.check(sum(seen.values())<=int(summary["retries"]),"more anomalous visits than retries")
        for slot in (0,1):
            part=[t for t in disk if t["slot"]==slot]
            counts.append(dict(key=key,mode=mode,pos=pos,slot=slot,calls=len(part),
                               row_visits=sum(t["rows"] for t in part),
                               payload=sum(t["rows"]*t["stride"] for t in part),
                               issued=sum(t["wire_bytes"] for t in part),
                               carried_rows=sum(t["first"]<t["wire_start"] for t in part),
                               anomalies=seen[slot]))
    return counts,events


def focus(g, counts, events, n, outputs):
    """Retrospective location in 2/4, fixed before observing 64/2. Use the row's starting byte."""
    plan,steps=g.account(n,outputs)
    records=[]
    for key in dict.fromkeys(c["key"] for c in counts):
        items=[r for r in counts if r["key"]==key]
        errors=[e for e in events if e["key"]==key]
        mode,={r["mode"] for r in items}
        if mode!="direct":
            continue
        region=set()
        hits=0
        for step in steps[1:]:
            for t in tiles(g,plan,step,mode):
                if t["tensor"]!="up" or t["wire_start"]!=t["matrix_start"]:
                    continue
                g.check(t["slot"]==0 and t["wire_bytes"]==524288 and t["stride"]==504,
                        "first Up geometry")
                region.add((step["pos"],t["call"]))
                hits+=t["rows"]-((262144+t["stride"]-1)//t["stride"])
        g.check(len(region)==24*(outputs-1),"first Up coverage")
        matching=sum((e["pos"],e["call"]) in region and e["bytes_from_wire_start"]>=262144 for e in errors)
        records.append(dict(key=key,steps=outputs-1,
                            slot0_rows=sum(c["row_visits"] for c in items if c["slot"]==0),
                            slot1_rows=sum(c["row_visits"] for c in items if c["slot"]==1),
                            focus_rows=hits,slot0_anomalies=sum(e["slot"]==0 for e in errors),
                            slot1_anomalies=sum(e["slot"]==1 for e in errors),
                            focus_anomalies=matching,carry_anomalies=sum(e["carried"] for e in errors)))
    return records


def audit(g, sector, word, order):
    counts,events=[],[]
    for root,label,keys in ((sector,"sector",g.ORDER),(word,"word",order)):
        for key in keys:
            raw=(root/(label+"-"+key+".txt")).read_text()
            a,b=replay(g,raw,key)
            counts.extend(a)
            events.extend(b)
    return {"slot-counts.csv":g.as_csv(counts),"slot-events.csv":g.as_csv(events),
            "slot-focus.csv":g.as_csv(focus(g,counts,events,2,4))}
