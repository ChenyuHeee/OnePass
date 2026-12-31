#!/usr/bin/env python3
"""Exact logical-byte planning for this 24-layer compact model. No board, model or solver required."""
from argparse import ArgumentParser
from bisect import bisect_right
from pathlib import Path
import csv
from statistics import median
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/"results"/"20261226"
PAGE=4096
POOL=64<<20
COUNT=24
BODY=8386560
VOCAB=76575744
ROW=504
UP=524160
LIMIT=1024
BATCH=8
STEP=COUNT*1024
TABLES=("capacity","layers","requests","replay","switch")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def write(file,rows):
    with file.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def groups(n):
    require(1<=n<=LIMIT,"positions outside 1..1024")
    return (n+3)//4


def extent(i):
    """Byte address of the first byte after the preceding i layer slabs."""
    require(0<=i<=COUNT,"slab number")
    width,extra=divmod(POOL//PAGE,COUNT)
    return PAGE*(width*i+min(i,extra))


def layout(n,i):
    """One-based layer, [base,hot_end) weights, [hot_end,end) KV. No padding."""
    require(1<=i<=COUNT,"layer number")
    base,end=extent(i-1),extent(i)
    hot_end=end-groups(n)*PAGE
    cached=hot_end-base
    gate=cached-UP
    require(0<gate<4864*ROW,"layout requires a different gate geometry")
    return dict(positions=n,layer=i,base=base,hot_end=hot_end,end=end,
                up=UP,gate=gate,gate_rows=gate//ROW,gate_tail=gate%ROW,
                cached=cached,kv_reserved=end-hot_end,kv_used=n*1024,
                nonresident=BODY-cached)


def kv_address(i,p,value):
    require(1<=i<=COUNT and 0<=p<LIMIT and value in (0,1),"invalid layer/position/kind")
    return extent(i)-(1+p//4)*PAGE+(4*value+p%4)*512


def geometry(root):
    rows=read(root/"tiles.csv")
    layers=[]
    for i in range(1,COUNT+1):
        tiles=[x for x in rows if int(x["layer"])==i]
        shape=[(x["field"],int(x["row"]),int(x["rows"]),int(x["bytes"])) for x in tiles]
        require(len(tiles)==19 and sum(s[3] for s in shape)==BODY,"unexpected matrix footprint")
        require(shape[9]==("up",0,1040,UP) and all(t[0]=="gate" and t[3]==ROW*t[2] for t in shape[4:9])
                and sum(t[2] for t in shape[4:9])==4864,"gate/up geometry")
        layers.append(shape)
    require(all(s==layers[0] for s in layers) and
            sum(int(x["bytes"]) for x in rows if x["layer"]=="0")==VOCAB,"model shape")
    shared=sorted((int(x["shared_at"]),int(x["layer"])-1,int(x["bytes"]))
                  for x in rows if int(x["shared_at"])>=0)
    require(shared[0][0]==0 and len(shared)==151 and
            all(a[0]+a[2]==b[0] for a,b in zip(shared,shared[1:])),"current B6 plan")
    # For a single fixed length, the best minimum residency with the old 19
    # indivisible tiles is the largest subset sum not exceeding the mean.
    sums={0}
    for *_,size in layers[0]:
        sums|={s+size for s in sums if s+size<=POOL//COUNT}
    return shared,sorted(sums)


def stripe(shared,n,pool=POOL):
    available=pool-COUNT*PAGE*groups(n)
    resident=[0]*COUNT
    for offset,i,size in shared:
        if offset+size>available:
            break
        resident[i]+=size
    return resident


def bound(n):
    usable=POOL-COUNT*PAGE*groups(n)
    return usable,COUNT*BODY+VOCAB-usable,BODY-(usable//(COUNT*PAGE))*PAGE


def frontier(root,shared,sums):
    other={int(x["positions"]):x for x in read(root/"kv-index"/"weights"/"distribution.csv")
           if x["storage"]=="control"}
    for n in range(4,LIMIT+1,4):
        cached,logical,peak=bound(n)
        current=stripe(shared,n)
        data=other[n]
        require(sum(current)==int(data["cached"]) and int(data["stripe_max"])==BODY-min(current),
                "observed plan differs")
        whole=BODY-sums[bisect_right(sums,cached//COUNT)-1]
        size=[layout(n,i) for i in range(1,COUNT+1)]
        require(sum(x["cached"] for x in size)==cached
                and max(x["nonresident"] for x in size)==peak
                and max(x["cached"] for x in size)-min(x["cached"] for x in size)<=PAGE,
                "did not achieve both page bounds")
        require(whole<=min(BODY-min(current),int(data["bytes_max"])),"unreachable integral bound")
        yield dict(first_position=n-3,last_position=n,kv_bytes=POOL-cached,
                   b6_cached=sum(current),optimal_cached=cached,b6_read=COUNT*BODY+VOCAB-sum(current),
                   optimal_read=logical,saved=cached-sum(current),b6_peak=BODY-min(current),
                   greedy_peak=int(data["bytes_max"]),fixed_tile_peak_bound=whole,page_peak=peak,
                   page_min=min(x["nonresident"] for x in size),
                   gate_tail_total=sum(x["gate_tail"] for x in size))


def batches(prompt,output,*,late=True):
    """Return (positions after this pass, includes output projection)."""
    require(prompt>0 and output>0 and prompt+output-1<=LIMIT,"invalid input/output length")
    n=0
    while n<prompt:
        count=(prompt-1)%BATCH+1 if n==0 and late else min(prompt-n,BATCH)
        n+=count
        yield n,n==prompt
    for step in range(1,output):
        yield prompt+step,True


def request(prompt,output,shared):
    target=list(batches(prompt,output))
    base=list(batches(prompt,output,late=False))
    cold=len(base)*COUNT*BODY+output*VOCAB
    today=cold-sum(sum(stripe(shared,n)) for n,_ in base[1:])
    full=cold-sum(bound(n)[0] for n,_ in base[1:])
    minimum=cold-sum(bound(n)[0] for n,_ in target[1:])
    require(cold>=today>=full>=minimum and len(target)==len(base),"request bound")
    return dict(prompt=prompt,output=output,passes=len(base),last_position=target[-1][0],
                first_batch=target[0][0],runner="B2" if len(base)==1 else "B6-first",
                no_cache=cold,b6_first=today,page_first=full,optimal=minimum,
                saved_vs_b6=today-minimum,from_packing=today-full,from_batch_order=full-minimum)


def optimum(p,g):
    """When KV can be committed after each layer, count the old rows at every pass boundary."""
    require(p>0 and g>0 and p+g-1<=LIMIT,"invalid request")
    b=(p+BATCH-1)//BATCH
    d=g-1
    reused=b+d-1
    previous=reused*p-BATCH*b*(b-1)//2+d*(d-1)//2
    return (b+d)*COUNT*BODY+g*VOCAB-reused*POOL+STEP*previous


def token_layout(n,i):
    """Allocation after finishing n positions. The previous pass supplied the hits for this one."""
    require(1<=i<=COUNT and 0<=n<=LIMIT,"bad layer or position")
    words,extra=divmod(POOL//4,COUNT)
    base=4*(words*(i-1)+min(i-1,extra))
    end=base+4*(words+int(i<=extra))
    return dict(base=base,end=end,hot_end=end-1024*n,kv=n*1024,cached=end-base-1024*n)


def runner_args(p,g):
    require(p>0 and g>0 and p+g-1<=LIMIT,"invalid request")
    policy="B2" if p<=BATCH and g==1 else "B6 --fill first --cache-mib 64 --pool-kib 65536"
    return f"--policy {policy} --batch {BATCH} --tile-kib 512 --budget-mib 80 --ctx {p+g-1} --new {g}"


def replay(root,shared):
    """Check existing real counters, without assigning times to a hypothetical layout."""
    phases=read(root/"phases.csv")+read(root/"sustained"/"phases.csv")
    capped=sorted((int(x["paged40_at"]),int(x["layer"])-1,int(x["bytes"]))
                  for x in read(root/"tiles.csv") if int(x["paged40_at"])>=0)
    prompts={"B6":2,"seq6first":2,"long6first":8,"long6":8,"wide6":16,"wide6c":16,"deep6":64}
    for row in phases:
        tag=row["tag"]
        if tag not in prompts:
            continue
        n=int(row["pos"])+int(row["input"])
        pool=65400*1024 if tag.startswith("long6") else POOL
        cache=sum(stripe(capped if tag=="wide6c" else shared,n,pool))
        first=tag.endswith("first") and row["pos"]=="0"
        vocab=n>=prompts[tag]
        expected=COUNT*BODY+(VOCAB if vocab else 0)-(0 if first else cache)
        require(int(row["read_bytes"])==expected and int(row["cached_bytes"])==cache and
                int(row["hit_bytes"])==(0 if first else cache) and
                int(row["kv_pool"])==groups(n)*COUNT*PAGE,"B6 counter mismatch "+row["file"])
        yield dict(file=row["file"],phase=row["phase"],positions=n,pool=pool,expected_bytes=expected,
                   logged_bytes=int(row["read_bytes"]),difference=int(row["read_bytes"])-expected)


def switch(root):
    # Only these paired data are used for an empirical latency cross-check.
    data=read(root/"analysis"/"generation-pairs.csv")
    rows=[r for r in data if r["base"]=="seq2" and r["variant"]=="seq6first"]
    require([int(r["generated"]) for r in rows]==list(range(1,17)) and
            all(int(r["rounds"])==4 for r in rows),"wrong sequence comparison")
    for row in rows:
        yield dict(prompt=2,output=row["generated"],passes=row["generated"],rounds=4,
                   b6_first_faster=row["lower"],delta_s=row["delta_s"],min_s=row["min_s"],
                   max_s=row["max_s"],byte_choice="B2" if row["generated"]=="1" else "B6-first")


def build(root,out):
    shared,sums=geometry(root)
    cap=list(frontier(root,shared,sums))
    layers=[layout(n,i) for n in (4,17,65,256,512,1024) for i in range(1,COUNT+1)]
    cases=[(2,1),(2,2),(2,3),(2,16),(8,2),(16,2),(17,2),(64,2),(256,16),
           (512,32),(1016,9),(1024,1),(1,1024)]
    requests=[request(p,g,shared) for p,g in cases]
    logs=list(replay(root,shared))
    require(len(logs)==(136 if any(x["file"].startswith("deep-") for x in logs) else 109),
            "incomplete B6 coverage")
    out.mkdir(parents=True,exist_ok=True)
    for name,items in zip(TABLES,(cap,layers,requests,logs,list(switch(root)))):
        write(out/(name+".csv"),items)
    print(f"256 exact bounds, 144 layer layouts, {len(logs)} original B6 phases, "
          f"median headroom {median(row['saved'] for row in cap):g} bytes")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--prompt",type=int,default=2)
    p.add_argument("--new",type=int,default=16)
    p.add_argument("--layers",action="store_true")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--out",type=Path)
    group.add_argument("--verify",action="store_true")
    group.add_argument("--args-only",action="store_true",help="print arguments for the measured a7-qwen")
    a=p.parse_args()
    if not (a.out or a.verify) and (min(a.prompt,a.new)<1 or a.prompt+a.new-1>LIMIT):
        p.error("positive lengths required, with prompt + new - 1 <= 1024")
    if a.out:
        build(a.root,a.out)
    elif a.args_only:
        print(runner_args(a.prompt,a.new))
    elif a.verify:
        with TemporaryDirectory() as temp:
            dest=Path(temp)
            build(a.root,dest)
            for name in TABLES:
                file=name+".csv"
                require((dest/file).read_bytes()==(a.root/"planner"/file).read_bytes(),file)
    else:
        shared,_=geometry(a.root)
        r=request(a.prompt,a.new,shared)
        print(f'{a.prompt} inputs, {a.new} outputs, {r["passes"]} passes. Current choice {r["runner"]}.')
        print(runner_args(a.prompt,a.new))
        tight=optimum(a.prompt,a.new)
        for key,amount in (("no_cache",r["no_cache"]),("b6_first",r["b6_first"]),
                           ("page_before",r["optimal"]),("token_after",tight),
                           ("max_saved_vs_b6",r["b6_first"]-tight)):
            print(f"{key:16} {amount:>13} B  {amount/2**20:>11.4f} MiB")
        print(f'Prototype first batch {r["first_batch"]}, maximum saving {(1-tight/r["b6_first"])*100:.5f}%.')
        print("Cold logical matrix traffic only. No wall-clock or device throughput estimate.")
        if a.layers:
            print("Per-layer allocation at the end, using the deferred per-position prototype.")
            prev=max(0,r["last_position"]-(1 if a.new>1 else BATCH))
            for i in range(1,COUNT+1):
                x=token_layout(r["last_position"],i)
                hit=token_layout(prev,i)["cached"] if prev else 0
                print(f'L{i:02}  weights {x["cached"]:7}  KV {x["kv"]:7}  '
                      f'last-pass reads {BODY-hit:7} bytes')


if __name__=="__main__":
    main()
