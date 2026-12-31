/* Included by the separate experimental layout.c only. Keep tile indices
   stable. A cached GATE prefix may end within a row. The consumer still
   receives a contiguous, verified matrix with the original row order. */
static void gate_part(Tile *dst, const Tile *first, unsigned row, unsigned rows)
{
    if (!rows || rows>CAP_ROWS) fail("gate tile bounds");
    unsigned distance=row*GATE_ROW;
    *dst=(Tile){
        .offset=first->offset+distance, .file_offset=first->file_offset+distance,
        .fallback_offset=first->fallback_offset+(uint64_t)row*first->fallback_stride,
        .fallback_stride=first->fallback_stride, .row=row, .rows=rows, .bytes=rows*GATE_ROW,
        .check_first=first->check_first+row, .cache_at=A7_DISK
    };
}

void a7_stream_reserve_kv(Stream *s, unsigned positions)
{
    uint64_t need=a7_kv_capacity(positions);
    if (s->worker || !positions || positions>1024 || s->pool_bytes!=LAYER_PAGES*A7_PAGE ||
        need<s->kv_bytes || !s->compact || s->tile_bytes!=(512u<<10))
        fail("invalid layer page reservation");
    if (s->kv_bytes==need) return;
    if (s->kv_bytes)
        s->evicted+=(unsigned)((need-s->kv_bytes)/A7_PAGE);
    const unsigned reserve=(unsigned)need/A7_LAYERS;
    s->kv_bytes=need;
    s->cache_payload=0;
    s->cache_count=0;
    for (unsigned l=0; l<A7_LAYERS; ++l) {
        const unsigned base=slab_end(l);
        const unsigned hot=slab_end(l+1)-reserve-base;
        Tile *gate=s->tiles+l*LAYER_TILES+4, *up=gate+GATE_TILES;
        const Tile ref=gate[0];
        if (up->bytes!=CAP_ROWS*GATE_ROW || ref.row!=0 || up->row!=0 || hot<=up->bytes)
            fail("unexpected projection layout");
        up->cache_at=base;
        s->cache_count++;
        s->cache_payload+=up->bytes;
        const unsigned available=hot-up->bytes, rows=available/GATE_ROW;
        const unsigned cached=(rows+CAP_ROWS-1)/CAP_ROWS;
        if (!cached || cached>=GATE_TILES || rows>=A7_FFN) fail("unsafe gate division");
        const unsigned left=A7_FFN-rows, suffix=GATE_TILES-cached;
        for (unsigned j=0; j<cached; ++j) {
            unsigned row=j*rows/cached;
            gate_part(gate+j,&ref,row,(j+1)*rows/cached-row);
            gate[j].cache_at=base+up->bytes+row*GATE_ROW;
            s->cache_count++;
            s->cache_payload+=gate[j].bytes;
        }
        for (unsigned j=0; j<suffix; ++j) {
            unsigned offset=j*left/suffix;
            gate_part(gate+cached+j,&ref,rows+offset,(j+1)*left/suffix-offset);
        }
        gate[cached].lead=available%GATE_ROW;
        gate[cached].lead_at=base+up->bytes+rows*GATE_ROW;
        s->cache_payload+=gate[cached].lead;
    }
    if (s->cache_payload+need!=s->pool_bytes) fail("lost pool bytes");
    /* Largest live byte offset is in the last layer. Earlier gaps hold KV. */
    s->cache_length=s->pool_bytes-reserve;
}
