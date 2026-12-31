/* One descending FP32 KV stack per layer. All slab sizes are logical multiples
   of 4 KiB. This does not require alignment of the backing malloc address. */
#ifndef A7_LAYER_PAGES_H
#define A7_LAYER_PAGES_H
enum { LAYER_PAGES=16384, LAYER_TILES=20, GATE_TILES=6, GATE_ROW=504, CAP_ROWS=1040 };

_Static_assert(A7_LAYERS==24 && A7_PAGE==4096 && A7_FFN==4864, "fixed compact geometry");
_Static_assert(A7_KV_PAGE*2*A7_KV*sizeof(float)==A7_PAGE, "one page across four positions");

static inline unsigned slab_end(unsigned count)
{
    unsigned extra=LAYER_PAGES%A7_LAYERS;
    return (count*(LAYER_PAGES/A7_LAYERS)+(count<extra ? count : extra))*A7_PAGE;
}

static inline float *a7_pool_row(const Stream *s, unsigned layer, unsigned position,
                                 unsigned value)
{
    unsigned base=slab_end(layer+1)-(position/A7_KV_PAGE+1)*A7_PAGE;
    return (float *)(s->cache+base)+(value*A7_KV_PAGE+position%A7_KV_PAGE)*A7_KV;
}
#endif
