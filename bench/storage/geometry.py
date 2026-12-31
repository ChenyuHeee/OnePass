"""A model of file address ranges. No card timing, FTL or page residency assumptions."""
from math import gcd
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"onepass"))
from replay import account, check
from bounds import as_csv

SLOT=512*1024
SECTOR=512
PAGE=4096
REQUEST=65536
WIDTH=896
FF=4864


def ceil(n,step):
    return (n+step-1)//step


def tensors():
    # Model header occupies a separate page. All norms and biases use bf16.
    cursor=PAGE+2*(WIDTH+24*(3*WIDTH+2*128))
    names=[("q",WIDTH,WIDTH),("k",128,WIDTH),("v",128,WIDTH),("o",WIDTH,WIDTH),
           ("gate",FF,WIDTH),("up",FF,WIDTH),("down",WIDTH,FF)]
    for layer in range(25):
        for name,rows,cols in names if layer<24 else [("vocab",151936,WIDTH)]:
            start=ceil(cursor,PAGE)*PAGE
            stride=cols//64*36
            size=rows*stride
            check(size%SECTOR==0,"tensor tail sector")
            yield dict(layer=layer+1 if layer<24 else "",matrix=name,file_offset=start,
                       gap_before=start-cursor,rows=rows,row_bytes=stride,bytes=size,
                       sectors=size//SECTOR,sector_period=SECTOR//gcd(SECTOR,stride),
                       page_period=PAGE//gcd(PAGE,stride))
            cursor=start+size
    check(cursor==278344704,"exact size")


def sectors(ranges):
    """Count distinct sectors in a monotone stream, excluding inter-tensor holes."""
    blocks=end=0
    for offset,n in ranges:
        stop=ceil(offset+n,SECTOR)
        blocks+=stop-max(end,offset//SECTOR)
        end=stop
    return blocks


def read_ranges(plan,step,paired=False):
    """The actual split points of E or F. A resident prefix is filled only in prefill."""
    n=step["pos"] or plan["prompt"]
    slab=plan["slab"]
    q=[0]+[(((24-i)*(slab//8)*191+128)%256-128 if paired else 0) for i in range(1,25)]
    retained=[((slab-n*1024)//504+q[i+1]-q[i])*504 for i in range(24)]
    for t in tensors():
        stride=t["row_bytes"]
        if t["layer"]:
            i=t["layer"]-1
            hot=min(retained[i],t["bytes"])
            retained[i]-=hot
        else:
            hot=plan["head"] if step["pos"] else 0
        check(hot%stride==0,"partial row")
        first=hot//stride
        for begin,end in ((0,first),(first,t["rows"])):
            if begin<first and step["pos"]:
                continue
            for row in range(begin,end,SLOT//stride):
                rows=min(SLOT//stride,end-row)
                yield t["file_offset"]+stride*row,stride*rows
    check(sum(retained)==0,"overflowing prefix")


def summary():
    files=list(tensors())
    check(files[-1]["file_offset"]==201768960 and len(files)==169 and
          sum(t["bytes"] for t in files)==277853184,"model envelope")
    phases=[]
    for p,g in ((64,2),(241,3),(512,2),(1023,2)):
        plan,steps=account(p,g)
        for v in ("E","F"):
            for t in steps:
                calls=list(read_ranges(plan,t,v=="F"))
                payload=sum(n for _,n in calls)
                blocks=sectors(calls)
                check(payload==t["read_bytes"] and 0<=blocks*SECTOR-payload<25*SECTOR,"phase counts")
                # Full sectors intersecting each independent range. Adjacent tiles can
                # share a sector under buffered I/O. Summing them is a hypothetical cost.
                independent=sum(ceil(off%SECTOR+n,SECTOR) for off,n in calls)
                phases.append(dict(program=v,prompt=p,pos=t["pos"],payload=payload,calls=len(calls),
                    unaligned_starts=sum(bool(off%SECTOR) for off,_ in calls),
                    unique_sectors=blocks,sector_slack_bytes=blocks*SECTOR-payload,
                    naive_extra_bytes=(independent-blocks)*SECTOR,
                    min_requests=ceil(blocks*SECTOR,REQUEST),raw_lower_s=f"{blocks*SECTOR/9375000:.6f}"))
    return {"tensors.csv":as_csv(files),"demand.csv":as_csv(phases)}


if __name__=="__main__":
    print(summary()["demand.csv"],end="")
