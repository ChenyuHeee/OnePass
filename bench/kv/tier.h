/* Experimental per-layer KV packing. Only included by the host decode replay.
   Each group has four positions. It grows from the top of the existing B6 pool. */
static uint32_t packed_mask, sparse_mask;
static unsigned group_bytes, starts[A7_LAYERS+1];

static void set_layers(void) {
    if (scanf("%x%x", &packed_mask, &sparse_mask)!=2 ||
        (packed_mask|sparse_mask)>>A7_LAYERS || (packed_mask & sparse_mask))
        fail("invalid layer masks");
    for (unsigned l=0; l<A7_LAYERS; ++l)
        starts[l+1]=starts[l]+((packed_mask>>l)&1 ? 2048 : 4096);
    group_bytes=starts[A7_LAYERS];
}

static void reserve_layers(Stream *s, unsigned positions) {
    /* Round up to whole 96 KiB increments to retain the original eviction code. */
    unsigned need=((positions+3)/4)*group_bytes;
    unsigned quantum=A7_KV_BYTES*A7_KV_PAGE;
    a7_stream_reserve_kv(s, ((need+quantum-1)/quantum)*A7_KV_PAGE);
}

static uint8_t *address(Runner *r, unsigned layer, unsigned pos, unsigned value) {
    Stream *s=&r->stream;
    unsigned n=(pos/4+1)*group_bytes;
    if (layer>=A7_LAYERS || value>1 || n>s->kv_bytes ||
        s->cache_length+n>s->pool_bytes) fail("KV and weight overlap");
    unsigned stride=(starts[layer+1]-starts[layer])/8;
    return s->cache+(s->pool_bytes-n)+starts[layer]+(4*value+pos%4)*stride;
}

static void store_layer(Runner *r, unsigned layer, unsigned pos,
                        unsigned value, const float *src) {
    uint8_t *dst=address(r,layer,pos,value);
    if (!((packed_mask>>layer)&1)) { memcpy(dst,src,A7_KV*sizeof(float)); return; }
    for (unsigned j=0; j<A7_KV; ++j) {
        uint32_t x;
        memcpy(&x,src+j,sizeof(x));
        uint16_t word=(uint16_t)((x+0x7fffu+((x>>16)&1))>>16);
        memcpy(dst+2*j,&word,sizeof(word));
    }
}

/* Two tiny scratch rows. Consumers finish one row before requesting the next. */
static inline float *kv_row(Runner *r, unsigned layer, unsigned pos, unsigned value) {
    static float buf[2][A7_KV];
    uint8_t *src=address(r,layer,pos,value);
    if (!((packed_mask>>layer)&1)) return (float *)src;
    for (unsigned j=0; j<A7_KV; ++j) {
        uint16_t bits;
        memcpy(&bits,src+2*j,sizeof(bits));
        uint32_t word=(uint32_t)bits<<16;
        memcpy(buf[value]+j,&word,sizeof(word));
    }
    return buf[value];
}
