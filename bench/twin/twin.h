#ifndef A7_TWIN_H
#define A7_TWIN_H
#include "dot4.h"
#include "word.h"

typedef unsigned TwinSums[2][4];

#ifdef RV32_FOUR
void a7_raw_eight(const CompactBlock *first, const CompactBlock *second, const Activation *x,
                  unsigned groups, TwinSums *raw);
#else
static inline void a7_raw_eight(const CompactBlock *first, const CompactBlock *second,
                                const Activation *x, unsigned groups, TwinSums *raw)
{
    for (unsigned g=0; g<groups; ++g) {
        TwinSums total={{0}};
        for (unsigned i=0; i<32; i+=8)
            for (unsigned t=0; t<4; ++t) {
                const uint32_t *p = x[4*g+t].pairs+i;
                for (unsigned u=0; u<2; ++u) {
                    const uint8_t *q=(u ? second : first)[g].weights+i;
                    total[u][t]+=(word_four(q,p)+word_four(q+4,p+4))>>16;
                }
            }
        memcpy(raw[g],total,sizeof(total));
    }
}
#endif

/* A bad fixed-point scale changes the entire affected row, independently
 * of its neighbour. Retain the exact original order of FP32 operations. */
static inline void twin_float(float *out, const CompactBlock *w, const Activation *x, unsigned groups)
{
    for (unsigned t=0; t<4; ++t) {
        float sum=0.0f;
        for (unsigned g=0; g<groups; ++g) {
            const Activation *a=x+4*g+t;
            sum+=(float)word_centered(w+g,a)*(a7_compact_scale(w[g].maximum)*a->scale);
        }
        out[t]=sum;
    }
}

static inline void twin4(float out[8], const CompactBlock *first, const CompactBlock *second,
                         const Activation *x, unsigned groups, const float *factor, const int *table)
{
    TwinSums raw[A7_FFN/A7_GROUP];
    a7_raw_eight(first,second,x,groups,raw);
    for (unsigned u=0; u<2; ++u) {
        const CompactBlock *w=u ? second : first;
        int64_t total[4]={0};
        unsigned g;
        for (g=0; g<groups; ++g) {
            unsigned idx=(unsigned)w[g].maximum-A7_FIXED_MAXIMUM_FIRST;
            if (!w[g].maximum) continue;
            if (idx>=A7_FIXED_MAXIMUM_COUNT || table[idx]<0) break;
            for (unsigned t=0; t<4; ++t) {
                const Activation *a=x+4*g+t;
                int centered=(int)raw[g][u][t]-a->sum_bias-127*w[g].sum;
                int scaled=centered*a->fixed_scale;
                total[t]+=(int64_t)scaled*table[idx];
            }
        }
        if (g<groups)
            twin_float(out+4*u,w,x,groups);
        else
            for (unsigned t=0; t<4; ++t)
                out[4*u+t]=(float)total[t]*factor[t];
    }
}
#endif
