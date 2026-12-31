/* Deterministic functional checks only. No model or performance measurements. */
#define _POSIX_C_SOURCE 200809L
#include "stream.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void check_geometry(void)
{
    Stream s;
    Layout model=a7_stored_layout(1), other=a7_stored_layout(0);
    a7_stream_init(&s,-1,-1,1,0,512*1024,1,NULL);
    for (int l=0;l<A7_LAYERS;++l)
        for (int f=Q_WEIGHT;f<FIELD_COUNT;++f)
            a7_stream_add(&s,model.layer[l][f],other.layer[l][f]);
    s.check_next+=A7_VOCAB;
    Range vocab=a7_stream_add(&s,model.embedding,other.embedding);
    assert(vocab.first==480);
    Plan plan={.policy=A7_SHARED,.pool_bytes=64u<<20,.fill=FILL_FIRST};
    plan.cache_limit=plan.pool_bytes-a7_kv_capacity(1);
    WeightSum empty={0};
    a7_stream_plan(&s,&plan,vocab.first,model.end,0,empty);
    assert(s.first_fill && !s.preload_bytes);
    memset(s.cache,0x5a,(size_t)s.pool_bytes);
    for (unsigned n=1;n<=1024;++n) {
        a7_stream_reserve_kv(&s,n);
        unsigned min=~0u,max=0,check=A7_VECTORS;
        assert(s.kv_bytes==a7_kv_capacity(n));
        assert(s.cache_payload+s.kv_bytes==plan.pool_bytes);
        assert(s.evicted==A7_LAYERS*((n-1)/4));
        for (unsigned l=0;l<A7_LAYERS;++l) {
            unsigned index=l*LAYER_TILES;
            unsigned hit=0,all=0,parts=0;
            for (unsigned f=Q_WEIGHT;f<FIELD_COUNT;++f) {
                Tensor src=model.layer[l][f],backup=other.layer[l][f];
                unsigned row=0,stride=a7_stored_row_bytes(src.cols,1);
                do {
                    assert(index<(l+1)*LAYER_TILES);
                    const Tile *t=s.tiles+index++;
                    assert(t->row==row && t->rows && t->bytes==t->rows*stride);
                    assert(t->bytes<=s.tile_bytes && t->check_first==check);
                    assert(t->offset==src.offset+row*stride && t->file_offset==t->offset);
                    assert(t->fallback_offset==backup.offset+row*a7_stored_row_bytes(src.cols,0));
                    assert(t->lead<stride && (!t->lead || t->cache_at==A7_DISK));
                    unsigned prefix=t->cache_at!=A7_DISK ? t->bytes : t->lead;
                    if (prefix) {
                        assert(f==UP_WEIGHT || f==GATE_WEIGHT);
                        unsigned expected=slab_end(l)+(f==GATE_WEIGHT ? CAP_ROWS*GATE_ROW : 0)+row*stride;
                        assert((t->lead ? t->lead_at : t->cache_at)==expected);
                        assert(expected+prefix<=slab_end(l+1)-s.kv_bytes/A7_LAYERS);
                        assert(s.cache[expected]==0x5a && s.cache[expected+prefix-1]==0x5a);
                    }
                    hit+=prefix;
                    parts+=(t->lead!=0);
                    all+=t->bytes;
                    row+=t->rows;
                    check+=t->rows;
                } while (row<src.rows);
                assert(row==src.rows);
            }
            assert(index==(l+1)*LAYER_TILES && all==8386560 && parts<=1);
            assert(slab_end(l)+hit+s.kv_bytes/A7_LAYERS==slab_end(l+1));
            if (min>hit) min=hit;
            if (max<hit) max=hit;
            for (unsigned value=0;value<2;++value) {
                uint8_t *ptr=(uint8_t *)a7_pool_row(&s,l,n-1,value);
                assert(ptr>=s.cache+slab_end(l)+hit && ptr+512<=s.cache+slab_end(l+1));
                uint32_t marker=n*100+l*2+value;
                memset(ptr,0,512);
                memcpy(ptr,&marker,4);
            }
        }
        assert(max-min==4096 && min==s.cache_payload/(A7_LAYERS*A7_PAGE)*A7_PAGE);
    }
    for (unsigned p=0;p<1024;++p)
        for (unsigned l=0;l<A7_LAYERS;++l)
            for (unsigned value=0;value<2;++value) {
                uint32_t marker;
                memcpy(&marker,a7_pool_row(&s,l,p,value),4);
                assert(marker==(p+1)*100+l*2+value);
            }
    a7_stream_destroy(&s);
}

/* Force a mixed row through first fill and later reads with a poisoned disk
   prefix. Only a real cache hit reconstructs the original bytes. */
static void check_prefix(unsigned lead)
{
    FILE *fp=tmpfile();
    assert(fp);
    unsigned char bytes[2*GATE_ROW],zeros[GATE_ROW]={0};
    for (unsigned i=0;i<sizeof(bytes);++i) bytes[i]=(unsigned char)(17*i+1);
    assert(fwrite(bytes,1,sizeof(bytes),fp)==sizeof(bytes) && !fflush(fp));
    WeightSum sums[2]={a7_weight_sum(bytes,GATE_ROW),a7_weight_sum(bytes+GATE_ROW,GATE_ROW)};
    Stream s;
    a7_stream_init(&s,fileno(fp),-1,1,1,2048,1,sums);
    s.cache=calloc(1,GATE_ROW);
    s.tiles=calloc(1,sizeof(Tile));
    s.slots[0].data=malloc(2048);
    s.slots[1].data=malloc(2048);
    assert(s.cache && s.tiles && s.slots[0].data && s.slots[1].data);
    s.tiles[0]=(Tile){.rows=2,.bytes=sizeof(bytes),.cache_at=A7_DISK,.lead=lead};
    s.first_fill=1;
    for (unsigned pass=0;pass<2;++pass) {
        if (pass) assert(pwrite(fileno(fp),zeros,lead,0)==(ssize_t)lead);
        a7_stream_start(&s,1);
        const void *data=a7_stream_take(&s,0);
        assert(!memcmp(data,bytes,sizeof(bytes)) && !memcmp(s.cache,bytes,lead));
        a7_stream_release(&s,0);
        a7_stream_finish(&s);
        assert(s.retries==0 && s.cached_bytes==(pass ? lead : 0));
        assert(s.streamed_bytes+s.cached_bytes==sizeof(bytes));
    }
    a7_stream_destroy(&s);
    fclose(fp);
}

int main(void)
{
    check_geometry();
    check_prefix(8);
    check_prefix(128);
    check_prefix(496);
    puts("Verified 1024 reservations, 49152 KV rows, matrix row identities and split reads");
    return 0;
}
