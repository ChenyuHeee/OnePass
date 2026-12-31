#!/usr/bin/env python3
"""Build the optional exact-byte prototype in a fresh folder. Leave the measured runner unchanged."""
from argparse import ArgumentParser
from pathlib import Path
import os
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def edit(s,old,new):
    if s.count(old)!=1:
        raise ValueError("unexpected source around "+old[:60])
    return s.replace(old,new)


def source_files():
    run,stream,header,layout=((ROOT/f).read_text() for f in ("run.c","stream.c","stream.h","layout.c"))
    # Reserve space for a sixth GATE descriptor. All row numbers, model
    # addresses and checksums remain canonical when the boundary moves.
    header=edit(header,"    unsigned check_first;","    unsigned check_first, lead, lead_at;")
    header=header[:header.index("/* Pool pages grow backwards.")]+'#include "pages.h"\n#endif\n'
    stream=edit(stream,"    Range range = {s->count, s->count + count};",r'''    int gate=s->count<A7_LAYERS*LAYER_TILES && s->count%LAYER_TILES==4;
    if (gate && (count!=5 || t.rows!=A7_FFN || stride!=GATE_ROW)) fail("gate geometry");
    Range range = {s->count, s->count + count + (unsigned)gate};''')
    stream=edit(stream,"    s->check_next += t.rows;",r'''    if (gate) s->tiles[s->count++]=(Tile){.cache_at=A7_DISK};
    s->check_next += t.rows;''')
    # Only a partial row (at most 503 bytes) needs assembly in a read slot.
    stream=edit(stream,"""    if (a7_read(s->matrix_fd, data, tile->bytes, tile->file_offset))
        return -1;
    if (a7_discard(s->matrix_fd, tile->file_offset, tile->bytes))""",
    """    const unsigned lead=s->first_fill ? 0 : tile->lead;
    if (lead) memcpy(data,s->cache+tile->lead_at,lead);
    if (a7_read(s->matrix_fd, (uint8_t *)data+lead, tile->bytes-lead, tile->file_offset+lead))
        return -1;
    if (a7_discard(s->matrix_fd, tile->file_offset+lead, tile->bytes-lead))""")
    stream=edit(stream,"s->streamed_bytes += tile->bytes;","s->streamed_bytes += tile->bytes-lead;")
    stream=edit(stream,"    return data;\n}",r'''    if (tile->lead) {
        if (s->first_fill || s->recovered) memcpy(s->cache+tile->lead_at,data,tile->lead);
        if (!s->first_fill) s->cached_bytes+=tile->lead;
    }
    return data;
}''')
    # Only B6 first-fill is accepted below. Keep the surrounding definitions
    # so the original compiler warning policy remains active.
    start=layout.index("void a7_stream_reserve_kv(")
    end=layout.index("/* B5 is a sidecar.",start)
    layout=layout[:start]+'#include "resize.h"\n\n'+layout[end:]
    layout=edit(layout,"    place(s, p, classifier);",r'''    if (p->policy==A7_SHARED) {
        if (p->fill!=FILL_FIRST || classifier!=A7_LAYERS*LAYER_TILES ||
            p->cache_limit>=p->pool_bytes || p->pool_bytes!=LAYER_PAGES*A7_PAGE)
            fail("unexpected page plan");
        s->pool_bytes=p->pool_bytes;
        unsigned n=(unsigned)(p->pool_bytes-p->cache_limit)/A7_KV_BYTES;
        a7_stream_reserve_kv(s,n);
    } else {
        place(s,p,classifier);
    }''')
    run=edit(run,"    unsigned generate = 1, ctx = 128, batch = 4, cache = 32, tile = 256, budget = 80;",
             "    unsigned generate = 1, ctx = 1024, batch = 8, cache = 64, tile = 512, budget = 80;")
    run=edit(run,"Plan plan = {.policy = A7_LEGACY};","Plan plan = {.policy = A7_SHARED, .fill = FILL_FIRST};")
    run=edit(run,'const char *label = "legacy";','const char *label = "layer-pages";')
    run=edit(run,'const char *fill = "eager";','const char *fill = "first";')
    run=edit(run,'            label = optarg;', '            label = "layer-pages";')
    run=edit(run,"    if ((plan.policy == A7_PACKED) != (plan.layout != NULL))",
             """    if (plan.policy!=A7_SHARED || plan.fill!=FILL_FIRST || batch!=8 || cache!=64 ||
        tile!=512 || (plan.pool_bytes && plan.pool_bytes!=64u*MIB) || ctx>1024 || float_dot)
        fail("layer-pages needs B6, fill first, batch 8, cache and pool 64 MiB, tile 512 KiB, ctx <= 1024");
    if ((plan.policy == A7_PACKED) != (plan.layout != NULL))""")
    run=edit(run,"a7_kv_capacity(prompt < batch ? prompt : batch)","a7_kv_capacity(1+(prompt-1)%batch)")
    run=edit(run,"for (unsigned i = 0; i < prompt; i += batch)","for (unsigned i = 0; i < prompt;)")
    run=edit(run,"unsigned count = prompt - i < batch ? prompt - i : batch;",
             "unsigned count = i ? batch : 1+(prompt-1)%batch;")
    run=edit(run,'i + count == prompt, "prefill");','i + count == prompt, "prefill");\n        i += count;')
    run=edit(run,"(double)r->stream.cache_length / MIB","(double)r->stream.cache_payload / MIB")
    run=edit(run,' evicted=%u',' evicted_pages=%u')
    start=run.index("static void usage(")
    end=run.index("int main(",start)
    run=run[:start]+r'''static void usage(const char *program)
{
    fprintf(stderr,"usage: %s [--new N] [--profile] [--fallback FILE] COMPACT ID... \n"
                   "Experimental layer-pages, FP32 KV, 64 MiB, --ctx <= 1024, batch 8, first fill.\n",
            program);
}

'''+run[end:]
    return {"run.c":run,"stream.c":stream,"stream.h":header,"layout.c":layout}


def build(dest,check=False):
    dest.mkdir(parents=True,exist_ok=False)
    for name,text in source_files().items():
        (dest/name).write_text(text)
    for f in "compact.c compact.h model.h kernel.h profile.h weights-check.h".split():
        shutil.copyfile(ROOT/f,dest/f)
    for f in ("resize.h","pages.h","check.c"):
        shutil.copyfile(HERE/f,dest/f)
    flags=["-O3","-ffp-contract=off","-Wall","-Wextra","-Werror","-pthread","stream.c","layout.c","compact.c"]
    env=os.environ.copy()
    if sys.platform=="darwin" and not env.get("SDKROOT"):
        env["SDKROOT"]=subprocess.check_output(["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
    for name,src in [("a7-qwen-pages","run.c"),("check-pages","check.c")]:
        subprocess.run([env.get("CC","cc"),*flags,src,"-lm","-o",name],cwd=dest,env=env,check=True)
    if check:
        subprocess.run(["./check-pages"],cwd=dest,check=True)
    print(dest/"a7-qwen-pages")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    build(args.out,args.check)
