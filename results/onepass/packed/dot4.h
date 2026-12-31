/* Four independent tokens share every unpacked byte and every weight scale.
 * The single-token path in ../kernel.h remains the numerical reference. */
#ifndef A7_DOT4_H
#define A7_DOT4_H
#include "plan.h"

static inline void dot4(float out[4], const CompactBlock *w, const PackedInput *x,
                        unsigned groups, const float *factors, const int *table)
{
    /* RV32: keep the four 64-bit sums out of the unpacking loop. At most
     * 76 rows of 5 words are live. Scales are shared by all four tokens. */
    struct { int scale, value[4]; } partial[A7_FFN/A7_GROUP];
    for (unsigned g=0; g<groups; ++g) {
        unsigned idx = (unsigned)w[g].maximum - A7_FIXED_MAXIMUM_FIRST;
        if (!w[g].maximum) { memset(&partial[g],0,sizeof(partial[g])); continue; }
        if (idx >= A7_FIXED_MAXIMUM_COUNT || table[idx] < 0) {
            /* The reference changes arithmetic for the entire row, not the
             * individual exceptional group. Discard partial sums as it does. */
            for (unsigned t=0; t<4; ++t)
                out[t] = a7_dot_compact_row(w,x[t],groups);
            return;
        }
        partial[g].scale=table[idx];
        unsigned dot[4] = {0};
        for (unsigned i=0; i<A7_GROUP/2; i+=8) {
            /* Each high half sums <= 16*15*254; no carries from the low
             * half. uint32_t multiplication deliberately discards the rest. */
            uint32_t sum[4] = {0};
            for (unsigned j=i; j<i+8; ++j) {
                uint32_t pair = w[g].weights[j];
                uint32_t lanes = (pair & 15u) | ((pair & 240u) << 12);
                for (unsigned t=0; t<4; ++t)
                    sum[t] += lanes*x[t][g].pairs[j];
            }
            for (unsigned t=0; t<4; ++t) dot[t] += sum[t] >> 16;
        }
        for (unsigned t=0; t<4; ++t) {
            int centered = (int)dot[t] - x[t][g].sum_bias - 127*w[g].sum;
            partial[g].value[t]=centered*x[t][g].fixed_scale;
        }
    }
    for (unsigned t=0; t<4; ++t) {
        int64_t total=0;
        for (unsigned g=0; g<groups; ++g)
            total += (int64_t)partial[g].value[t]*partial[g].scale;
        out[t]=(float)total*factors[t];
    }
}
#endif
