/* A 64 MiB pool divided in units of 4 bytes. Keep each new K/V pair
   contiguous and append below older rows after consuming this layer. */
#ifndef A7_TOKEN_KV_H
#define A7_TOKEN_KV_H
enum { LAYER_PAGES=16384, LAYER_TILES=20, GATE_TILES=6, GATE_ROW=504, CAP_ROWS=1040 };
enum { POSITION_BYTES=1024, WORDS=LAYER_PAGES*A7_PAGE/sizeof(float) };
_Static_assert(A7_LAYERS==24 && A7_PAGE==4096 && A7_FFN==4864, "compact geometry");
_Static_assert(A7_KV_PAGE==1 && 2*A7_KV*sizeof(float)==POSITION_BYTES, "per-token KV");
_Static_assert(sizeof(float)==4 && _Alignof(CompactBlock)<=4, "word alignment");

static inline unsigned slab_end(unsigned count)
{
    unsigned extra=WORDS%A7_LAYERS;
    return (count*(WORDS/A7_LAYERS)+(count<extra ? count : extra))*sizeof(float);
}

static inline float *a7_pool_row(const Stream *s, unsigned layer, unsigned position,
                                 unsigned value)
{
    unsigned end=slab_end(layer+1);
    return (float *)(s->cache+end-(position+1)*POSITION_BYTES)+value*A7_KV;
}
#endif
