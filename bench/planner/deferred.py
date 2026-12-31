#!/usr/bin/env python3
"""Generate a second, isolated runner. Consume each layer before assigning new KV rows."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys

from build import ROOT, HERE, edit, source_files
from check_output import file_hash
from solve import ROOT as RESULTS, require

FLAGS=["-O3","-ffp-contract=off","-Wall","-Wextra","-Werror","-pthread"]
INPUTS={
    "short":(["12522","5193"],16,32,"sustained-host/seq6first.txt"),
    "limit":(("12522 5193 264 882 11 1052 572 264".split()*128)[:-1],2,1024,"context/elastic.txt")
}


def sources():
    items=source_files()
    stream=edit(items["stream.h"],"A7_KV_PAGE = 4","A7_KV_PAGE = 1")
    items["stream.h"]=edit(stream,'#include "pages.h"','#include "token-kv.h"')
    run=items["run.c"].replace("layer-pages","deferred-kv").replace("evicted_pages","evicted_kib")
    run=edit(run,"    unsigned context;","    unsigned context, batch_start;")
    run=edit(run,"    if (r->stream.pool_bytes)\n        return a7_pool_row",r'''    /* Projections for the current causal prefix already occupy the Batch
       workspace. Apply the bias and rotation in place. Only old rows live in
       the pool while this layer's weights are still needed. */
    if (pos>=r->batch_start) {
        unsigned local=pos-r->batch_start;
        if (local>=MAX_BATCH) fail("invalid in-batch index");
        return value ? r->batch.v[local] : r->batch.k[local];
    }
    if (r->stream.pool_bytes)
        return a7_pool_row''')
    run=edit(run,"    if (r->stream.pool_bytes)\n        a7_stream_reserve_kv(&r->stream, position + count);",
             r'''    r->batch_start=position;
    if (r->stream.kv_bytes!=a7_kv_capacity(position ? position : count))
        fail("unexpected previous KV boundary");''')
    run=edit(run,"        if (r->profile) {\n            double now",r'''        /* DOWN has been released, and the file worker can only move forward.
           The consumer is the sole owner of this layer's retiring weights.
           Copy before the next layer overwrites the Batch scratch arrays. */
        for (unsigned t=0; t<count; ++t) {
            memcpy(a7_pool_row(&r->stream,layer,position+t,0),b->k[t],sizeof b->k[t]);
            memcpy(a7_pool_row(&r->stream,layer,position+t,1),b->v[t],sizeof b->v[t]);
        }
        if (r->profile) {
            double now''')
    run=edit(run,'    a7_stream_finish(&r->stream);',r'''    a7_stream_finish(&r->stream);
    /* Do not change any tile metadata until the reader has joined. */
    a7_stream_reserve_kv(&r->stream, position+count);''')
    items["run.c"]=run
    items["resize.h"]=edit((HERE/"resize.h").read_text(),"(need-s->kv_bytes)/A7_PAGE",
                           "(need-s->kv_bytes)/POSITION_BYTES")
    items["token-kv.h"]=(HERE/"token-kv.h").read_text()
    test=edit((HERE/"check.c").read_text(),"A7_LAYERS*((n-1)/4)","A7_LAYERS*(n-1)")
    test=edit(test,"max-min==4096 && min==s.cache_payload/(A7_LAYERS*A7_PAGE)*A7_PAGE",
              "max-min==4 && min==s.cache_payload/(A7_LAYERS*4)*4")
    test=edit(test,"    check_prefix(8);","    check_prefix(4);\n    check_prefix(8);")
    items["check.c"]=test
    for f in "compact.c compact.h model.h kernel.h profile.h weights-check.h".split():
        items[f]=(ROOT/f).read_text()
    return items


def compile_into(dest):
    dest.mkdir(exist_ok=False,parents=True)
    for name,text in sources().items():
        (dest/name).write_text(text)
    env=os.environ.copy()
    if sys.platform=="darwin" and not env.get("SDKROOT"):
        env["SDKROOT"]=subprocess.check_output(["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
    for src,name in (("run.c","a7-qwen-deferred"),("check.c","check-deferred")):
        subprocess.run([env.get("CC","cc"),*FLAGS,"stream.c","layout.c","compact.c",src,
                        "-lm","-o",name],cwd=dest,env=env,check=True)


def identities(root):
    digests={f"generated/{name}":sha256(text.encode()).hexdigest() for name,text in sources().items()}
    for f in ("deferred.py","build.py","token-kv.h","resize.h","check.c"):
        digests[f]=file_hash(HERE/f)
    hashes=(root/"context"/"inputs.sha256").read_text().splitlines()
    digests["model.a7q4c"],digests["model.a7q4c.sums"]=[r[:64] for r in hashes[1:3]]
    return digests


def args_for(key):
    prompt,generated,ctx,_=INPUTS[key]
    return ["--ctx",str(ctx),"--new",str(generated),"--profile","model.a7q4c",*prompt]


def capture(root,dest,model,out):
    digests=identities(root)
    for suffix in ("",".sums"):
        require(file_hash(Path(str(model)+suffix))==digests["model.a7q4c"+suffix],"model identity")
    for name in ("check-deferred","a7-qwen-deferred"):
        digests[name]=file_hash(dest/name)
    out.mkdir(exist_ok=False,parents=True)
    with (out/"build.txt").open("x") as f:
        f.write(" ".join(FLAGS)+"\n")
        for name,value in digests.items():
            f.write(f"{value}  {name}\n")
    with (out/"addresses.txt").open("xb") as f:
        subprocess.run([dest/"check-deferred"],stdout=f,stderr=subprocess.STDOUT,check=True)
    for key in INPUTS:
        args=args_for(key)
        with (out/(key+".txt")).open("xb") as f:
            f.write(("args "+" ".join(args)+"\n").encode())
            f.flush()
            args[args.index("model.a7q4c")]=str(model)
            subprocess.run([dest/"a7-qwen-deferred",*args],stdout=f,stderr=subprocess.STDOUT,
                           check=True,timeout=1800)
        print("Completed correctness vector",key,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--root",type=Path,default=RESULTS)
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if bool(a.model)!=bool(a.out):
        p.error("--model and --out are used together")
    compile_into(a.dest)
    if a.model:
        capture(a.root,a.dest,a.model,a.out)
    else:
        subprocess.run([a.dest/"check-deferred"],check=True)
