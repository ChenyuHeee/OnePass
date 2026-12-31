#!/usr/bin/env python3
"""Recompute KV selectivity, page visibility, teacher metrics and cache-budget estimates."""
from argparse import ArgumentParser
from hashlib import sha256
from math import ceil, sqrt
from pathlib import Path
from statistics import mean
import csv
import re

from capture import HERE, ROOT, SOURCES, digest, instrument, signature
from decode import source, treatments
from inputs import CASES, DECODE, budgets

TABLES = ["plans", "quality", "budget"]
MIB = 1 << 20


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def checks(path):
    return {name:h for h,name in re.findall(r"^([a-f0-9]{64})  (.+)$",path.read_text(),re.M)}


def check_sources(root, folder):
    build = checks(folder/"raw"/"build.txt")
    versions = checks(folder/"masks"/"version.txt")
    decode = checks(folder/"decodes"/"inputs.sha256")
    for script,group in [("capture.py",build), ("inputs.py",versions), ("measure.py",versions),
                         ("decode.py",decode), ("shadow.h",decode)]:
        require(digest(HERE/script)==group[script],script)
    for name in SOURCES:
        require(digest(ROOT/name)==build[name],name)
    main = checks(root/"host"/"inputs.sha256")
    for name in ("reference.a7q4c", "reference.a7q4c.sums"):
        require(main[name]==build[name],name)
    require(sha256(instrument().encode()).hexdigest()==build["trace.c"],"capture source")
    require(sha256(source().encode()).hexdigest()==decode["compare.c"],"decoder source")
    require(len({build["native"],build["capture"],decode["compare"]})==3,"build identity")


def groups(mask, width):
    """Return one bit at the low end of each occupied group of width positions."""
    x = mask
    jump = 1
    while jump<width:
        x |= x >> jump
        jump *= 2
    return x & ((1 << 1024)-1)//((1 << width)-1)


def read_layer(row, method, r, k):
    n = int(row["n"])
    a,b,c,d = (int(row[col],16) for col in ("k0","k1","v0","v1"))
    require(0 < n <= 1024 and all(0<x<1<<n for x in (a,b,c,d)), "position out of range")
    require(not ((c & ~a) | (d & ~b)), "V row absent from K candidates")
    require(all(k<=x.bit_count()<=7*k for x in (c,d)), "V head union")
    cand, selected = groups(a|b,4), groups(c|d,4)
    if method=="rows":
        require(int(row["rows"])==14*r and all(r<=x.bit_count()<=7*r for x in (a,b)), "K rows")
    else:
        require(a==b and cand.bit_count()==r//4 and
                a==((cand*15) & ((1<<n)-1)) and int(row["rows"])==14*a.bit_count(),
                "shared block, including partial tail")
    all4 = ceil(n/4)
    # In each aligned layer block K is first, V second. For a +8 byte base
    # displacement only the last V row of KV head 1 can spill across the page.
    spill = groups(d & (groups((1<<1024)-1,4)<<3),4)
    # Separate contiguous K and V slabs by KV head hold 16 rows per 4 KiB page.
    key_pages, value_pages = (sum(groups(x,16).bit_count() for x in pair)
                              for pair in ((a,b),(c,d)))
    require((selected & ~cand)==0 and key_pages>=value_pages>0, "selected page coverage")
    return [cand.bit_count()/all4, selected.bit_count()/all4, spill.bit_count()/all4,
            key_pages/(2*ceil(n/16)), value_pages/(2*ceil(n/16)),
            (a.bit_count()+b.bit_count())/(2*n), (c.bit_count()+d.bit_count())/(2*n)]


def read_plan(folder, name, method, r, k, steps):
    path=folder/"masks"/f"{name}-{method}-{r}-{k}.csv"
    with path.open() as f:
        data = list(csv.DictReader(f))
    prefill = CASES[name]
    expect = [(prefill+step, l) for step in range(1,steps+1) for l in range(24)]
    require([(int(d["n"]),int(d["layer"])) for d in data]==expect, "missing or repeated layer")
    observed = [read_layer(row,method,r,k) for row in data]
    values,upper = [],[]
    for x in data:
        m, u = ([float(y) for y in x[col].split()] for col in ("mass","upper"))
        require(len(m)==len(u)==14 and all(0<=a<=b+1e-8 and b<=1.00000001 for a,b in zip(m,u)),
                "retained mass")
        require(0<=int(x["peak_hits"])<=14 and int(x["peak_hits"])<=int(x["recall_hits"])<=14*k,
                "top-k hits")
        require(0<=float(x["squared_error"])<1e12 and 0<float(x["dense_squared"])<1e12,
                "invalid output norm")
        values.extend(m)
        upper.extend(u)
    heads=len(values)
    rates=[mean(column) for column in zip(*observed)]
    result = dict(case=name, method=method, r=r, k=k, steps=steps, heads=heads)
    fractions = dict(k_block=rates[0],v_block=rates[1],extra_v_aligned=0,
                     extra_v_shift8=rates[2],extra_v_shift2048=rates[1],
                     split_k=rates[3],split_v=rates[4],k_unique=rates[5],v_unique=rates[6],
                     top1=sum(int(x["peak_hits"]) for x in data)/heads,
                     recall=sum(int(x["recall_hits"]) for x in data)/(heads*k),
                     mass=mean(values),p10_mass=sorted(values)[ceil(heads/10)-1],optimal=mean(upper),
                     pv_relative_l2=sqrt(sum(float(x["squared_error"]) for x in data)/
                                         sum(float(x["dense_squared"]) for x in data)))
    result.update({field:f"{frac:.8f}" for field,frac in fractions.items()})
    return result


def native(folder,name):
    raw=folder/"raw"/name
    ids=list(map(int,(raw/"prompt.txt").read_text().split()))
    require(len(ids)==CASES[name] and min(ids)>=0 and max(ids)<151936, "invalid input")
    if name=="story":
        deep=(HERE.parent/"memory"/"deep.sh").read_text()
        require(ids==list(map(int,re.search("prompt='([^']+)'",deep).group(1).split())),"board prompt")
    require(list(checks(raw/"state.sha256"))==[name+".f32"],"state digest")
    a,b=[(raw/(s+".txt")).read_text() for s in ("native","capture")]
    lines,full=signature(a)
    require(signature(b)==(lines,full) and 2<=len(lines)==len(full)<=DECODE+1,"trace altered output")
    for log in (a,b):
        require(f"done generated={len(lines)} " in log and "plan policy=B6 " in log and
                len(re.findall("^decode pos=",log,re.M))==len(lines)-1,"incomplete prompt")
        require(not re.search(r"(?:retries|fallback_rows)=[1-9]",log),"recovery in host run")
    targets = [int(line.split()[1]) for line in lines]
    require(len(lines)==DECODE+1 or targets[-1] in (151643,151645),"short response")
    return targets,full[1:]


def read_decode(folder,name,method,r,k,free,targets,full):
    style = "free" if free else "forced"
    p=folder/"decodes"/name/f"{method}-{r}-{k}-{style}.txt"
    log=p.read_text()
    steps=len(targets)-1
    title = f"request {method} {r} {k} {steps} {int(free)} "+" ".join(map(str,targets))
    require(log.splitlines()[0]==title and "plan policy=B6 " in log, "decode configuration")
    require(not re.search(r"(?:retries|fallback_rows)=[1-9]",log), "decode recovery")
    choices=[dict(x.split("=",1) for x in line.split()[1:])
             for line in log.splitlines() if line.startswith("choice ")]
    logits=signature(log)[1]
    answers=[]
    require(0<len(choices)==len(logits)<=steps and
            len(re.findall("^decode pos=",log,re.M))==len(choices),"missing decode")
    for j,s in enumerate(choices,1):
        ref=answers[-1] if free and answers else targets[j-1]
        require(int(s["step"])==j and int(s["input"])==ref and int(s["target"])==targets[j],
                "teacher prefix mismatch")
        require(0<=int(s["answer"])<151936 and 0<=float(s["nll"])<1e6,"invalid replay")
        require(int(s["heads"])==(336*j if method=="grouped" else 0),"grouped check count")
        answers.append(int(s["answer"]))
    require(len(answers)==steps or (free and answers[-1] in (151643,151645)), "short non-stop")
    if method in ("dense","grouped"):
        require(answers==targets[1:] and logits==full,"dense reference mismatch")
    return answers, [float(x["nll"]) for x in choices], logits


def quality(folder,name,targets,full):
    base = None
    for method,r,k in treatments(name):
        forced, nll, logits = read_decode(folder,name,method,r,k,False,targets,full)
        natural, _, hashes = read_decode(folder,name,method,r,k,True,targets,full)
        if method=="dense":
            base = nll
        if method=="grouped":
            require(base==nll, "different grouped NLL")
        same=next((i for i,(x,y) in enumerate(zip(natural,targets[1:])) if x!=y), len(natural))
        require(logits[:same+1]==hashes[:same+1], "free prefix mismatch")
        match=sum(a==b for a,b in zip(forced,targets[1:]))
        yield dict(case=name, method=method, r=r if method in ("rows","shared") else "",
                   k=k if method not in ("dense","grouped") else "", steps=len(full),
                   forced_match=match, free_prefix=same, free_steps=len(natural),
                   same_logits=sum(a==b for a,b in zip(logits,full)),
                   nll=f"{mean(nll):.9f}", delta_nll=f"{mean(nll)-mean(base):.9f}",
                   checked_heads=336*len(full) if method=="grouped" else 0)


def budgets_by_length(root):
    with (root/"tiles.csv").open() as f:
        ends=sorted(int(t["shared_at"])+int(t["bytes"]) for t in csv.DictReader(f)
                    if int(t["shared_at"])>=0)
    with (root/"context"/"growth.csv").open() as f:
        reference={int(row["positions"]):int(row["cached_bytes"]) for row in csv.DictReader(f)
                   if row["case"]=="elastic"}
    for n in [65,72,256,512,1024]:
        reserved = ceil(n/4)*98304
        codes = 24*2*64*n//2
        meta = 24*2*64*2*4
        def retained(cost):
            return max(end for end in ends if end+reserved+cost<=64*MIB)
        base=retained(0)
        if n in reference:
            require(reference[n]==base, "B6 tile calculation")
        after=retained(codes+meta)
        yield dict(positions=n, kv_bytes=24576*n, reserved=reserved, code_bytes=codes, scales=meta,
                   index_bytes=codes+meta, cached=base, with_index=after, extra_matrix_bytes=base-after)


def build(root, out):
    folder=root/"kv-index"
    check_sources(root,folder)
    plans,quality_rows=[],[]
    for name in CASES:
        targets,full=native(folder,name)
        for r,k in budgets(name):
            for method in ("rows","shared"):
                plans.append(read_plan(folder,name,method,r,k,len(full)))
        quality_rows.extend(quality(folder,name,targets,full))
    require(len(plans)==len(list((folder/"masks").glob("*.csv"))),"extra plan")
    require(2*len(quality_rows)==len(list((folder/"decodes").glob("*/*.txt"))),"extra decode")
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in zip(TABLES,(plans,quality_rows,list(budgets_by_length(root)))):
        with (out/(name+".csv")).open("x", newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(f"Verified {len(CASES)} host traces, {len(plans)} mask sets and {2*len(quality_rows)} decode runs")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    build(args.root,args.out or args.root/"kv-index")
