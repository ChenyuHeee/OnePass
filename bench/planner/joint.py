#!/usr/bin/env python3
"""Build a private copy that jointly selects the prefill width and the weight/KV pool."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys

from build import ROOT, HERE, edit
from check_output import file_hash
from deferred import FLAGS, INPUTS, sources as deferred
from solve import ROOT as RESULTS, require

NAMES=("a7-qwen-joint","a7-qwen-control")
MEASURED="run.c stream.c layout.c stream.h compact.c compact.h model.h kernel.h profile.h weights-check.h".split()


def sources():
    items=deferred()
    del items["check.c"]
    token=items["token-kv.h"]
    token=edit(token,", WORDS=LAYER_PAGES*A7_PAGE/sizeof(float)","")
    token=edit(token,"slab_end(unsigned count)\n{",
               "slab_end(const Stream *s,unsigned count)\n{\n    unsigned words=(unsigned)(s->pool_bytes/4);")
    token=token.replace("WORDS","words").replace("slab_end(layer+1)","slab_end(s,layer+1)")
    items["token-kv.h"]=token
    resize=edit(items["resize.h"],"s->pool_bytes!=LAYER_PAGES*A7_PAGE",
                "s->pool_bytes>(64u<<20) || s->pool_bytes<(37u<<20)")
    items["resize.h"]=resize.replace("slab_end(l","slab_end(s,l")
    items["layout.c"]=edit(items["layout.c"],"p->pool_bytes!=LAYER_PAGES*A7_PAGE",
                         "p->pool_bytes>(64u<<20) || p->pool_bytes<(37u<<20)")
    for f in ("scratch.h","joint.h"):
        items[f]=(HERE/f).read_text()
    run=items["run.c"].replace("deferred-kv","joint")
    run=edit(run,"MAX_BATCH = 8","MAX_BATCH = 1024")
    start=run.index("typedef struct {\n    float x[MAX_BATCH]")
    run=run[:start]+'#include "scratch.h"'+run[run.index("} Batch;",start)+len("} Batch;"):]
    run=edit(run,"    if (r->estimated > (uint64_t)budget * MIB) {",r'''    if (r->estimated-weights_kv>FIXED_BYTES) fail("fixed overhead exceeds reserved 8 MiB");
    r->estimated+=(uint64_t)TOKEN_SCRATCH*r->batch.width;
    if (r->estimated > (uint64_t)budget * MIB) {''')
    run=edit(run,"        if (local>=MAX_BATCH)","        if (local>=r->batch.width)")
    # Keep four rows together when several tokens are available. Preserve the
    # original group order inside every dot, and the ordering of causal attention.
    run=edit(run,r'''        for (unsigned row = 0; row < tile->rows; ++row) {
            const void *weight = blocks + (size_t)row * stride;
            for (unsigned t = 0; t < count; ++t)
                out[t][tile->row + row] = dot(r, weight, t, groups);
        }''',r'''        for (unsigned start_row=0; start_row<tile->rows; start_row+=4) {
            unsigned end=start_row+4<tile->rows ? start_row+4 : tile->rows;
            for (unsigned t=0; t<count; ++t)
                for (unsigned row=start_row; row<end; ++row) {
                    const void *weight=blocks+(size_t)row*stride;
                    float v=dot(r,weight,t,groups);
                    if (out) out[t][tile->row+row]=v;
                    else apply_up(&r->batch,t,tile->row+row,v);
                }
        }''')
    start=run.index("        matvec(r, range[UP_WEIGHT]")
    end=run.index("        prepare(b, A7_FFN",start)
    run=run[:start]+"        matvec(r, range[UP_WEIGHT], A7_FFN, NULL, A7_DIM, count);\n"+run[end:]
    run=edit(run,"Experimental joint, FP32 KV, 64 MiB, --ctx <= 1024, batch 8, first fill.",
             "Experimental joint, FP32 KV, automatic pool and batch, <=1024 positions.")
    run=edit(run,"ctx = 1024, batch = 8","ctx = 1024, batch = 0")
    start=run.index("    if (plan.policy!=A7_SHARED")
    end=run.index("    if ((plan.policy == A7_PACKED)",start)
    run=run[:start]+r'''    if (plan.policy!=A7_SHARED || plan.fill!=FILL_FIRST || batch || cache!=64 ||
        tile!=512 || plan.pool_bytes || ctx>1024 || float_dot || budget!=80)
        fail("joint chooses the batch and pool, use --ctx <= 1024 with default memory settings");
'''+run[end:]
    run=edit(run,'        fail("prompt and generation would exceed --ctx");',r'''        fail("prompt and generation would exceed --ctx");
    Choice best=choose(prompt,generate);
    if (!best.width) fail("invalid request");
    batch=best.width;
    plan.pool_bytes=best.pool;
    if (profile)
        fprintf(stderr,"joint batch=%u pool=%u scratch=%u planned=%" PRIu64 "\n",
                batch,best.pool,TOKEN_SCRATCH*batch,best.reads);''')
    run=edit(run,"    r->profile = profile;","    init_batch(&r->batch,batch);\n    r->profile = profile;")
    run=edit(run,"    free(r);","    free(r->batch.x);\n    free(r);")
    items["run.c"]=run
    return items


def vectors(root):
    prompt=(root/"kv-index"/"raw"/"story"/"prompt.txt").read_text().split()
    require(len(prompt)==64,"long input length")
    return dict(short=INPUTS["short"],deep=(prompt,2,1024,"control-deep.txt"),limit=INPUTS["limit"])


def arguments(root,key,control=False):
    ids,n,ctx,_=vectors(root)[key]
    base=["--ctx",str(ctx),"--new",str(n),"--profile"]
    if control:
        base+=["--policy","B6","--fill","first","--batch","8","--cache-mib","64",
               "--pool-kib","65536","--tile-kib","512"]
    return [*base,"model.a7q4c",*ids]


def identities(root):
    d={f"generated/{name}":sha256(text.encode()).hexdigest() for name,text in sources().items()}
    d.update({f"control/{name}":file_hash(ROOT/name) for name in MEASURED})
    for name in ("joint.py","joint.h","scratch.h","deferred.py","build.py","resize.h","token-kv.h"):
        d[name]=file_hash(HERE/name)
    lines=(root/"context"/"inputs.sha256").read_text().splitlines()
    d["model.a7q4c"],d["model.a7q4c.sums"]=[line[:64] for line in lines[1:3]]
    return d


def build(dest):
    dest.mkdir(parents=True,exist_ok=False)
    for name,content in sources().items():
        (dest/name).write_text(content)
    env=os.environ.copy()
    if sys.platform=="darwin" and not env.get("SDKROOT"):
        env["SDKROOT"]=subprocess.check_output(["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
    for src,name in zip([dest,ROOT],NAMES):
        subprocess.run([env.get("CC","cc"),*FLAGS,"stream.c","layout.c","compact.c","run.c",
                        "-lm","-o",dest.resolve()/name],cwd=src,env=env,check=True)


def capture(root,dest,model,out):
    hashes=identities(root)
    for suffix in ("",".sums"):
        require(file_hash(Path(str(model)+suffix))==hashes["model.a7q4c"+suffix],"model identity")
    for name in NAMES:
        hashes[name]=file_hash(dest/name)
    out.mkdir(exist_ok=False,parents=True)
    with (out/"build.txt").open("x") as f:
        f.write(" ".join(FLAGS)+"\n")
        for name,value in hashes.items():
            f.write(f"{value}  {name}\n")
    for key,control in (("deep",True),("deep",False),("short",False),("limit",False)):
        args=arguments(root,key,control)
        label=("control-" if control else "")+key
        with (out/(label+".txt")).open("xb") as log:
            log.write(("args "+" ".join(args)+"\n").encode())
            log.flush()
            args[args.index("model.a7q4c")]=str(model)
            subprocess.run([dest/NAMES[int(control)],*args],stdout=log,stderr=subprocess.STDOUT,
                           check=True,timeout=1800)
        print("Finished output check",label,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--root",type=Path,default=RESULTS)
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if bool(a.model)!=bool(a.out):
        p.error("--model and --out are used together")
    build(a.dest)
    if a.model:
        capture(a.root,a.dest,a.model,a.out)
