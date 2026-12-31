/* Dump the precise read intervals of a materialized E or F, without a model. */
#include "plan.h"
#include <stdio.h>
#include <inttypes.h>

static void record(unsigned prompt,unsigned steps)
{
    Arena a=placement(prompt);
    Layout compact=a7_stored_layout(1), fallback=a7_stored_layout(0);
    Tile tiles[MAX_TILES];
    Walk w;
    Stream s={.tiles=tiles,.tile_bytes=TILE_SIZE,.compact=1};
    for (unsigned i=0; i<steps; ++i) {
        unsigned pos=i ? prompt+i-1 : 0;
        if (build_walk(&s,&w,a,&compact,&fallback,pos,prompt)) abort();
        for (unsigned j=0; j<s.count; ++j) {
            const Tile *t=&s.tiles[j];
            if (!pos || t->cache_at==A7_DISK)
                printf("%u %u %" PRIu64 " %u\n",prompt,pos,t->file_offset,t->bytes);
        }
    }
}

int main(void)
{
    record(64,2);
    record(241,3);
    record(512,2);
    record(1023,2);
    return 0;
}
