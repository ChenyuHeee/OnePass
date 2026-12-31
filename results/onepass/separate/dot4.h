/* Four independent tokens share every unpacked byte and every weight scale.
 * The single-token path in ../kernel.h remains the numerical reference. */
#ifndef A7_DOT4_H
#define A7_DOT4_H
#include "plan.h"

/* Keep the 64-bit reduction live in the caller, outside the RV32 integer
 * working set. With 4 input pointers, 4 running totals, 4 subtotals and
 * loop state, expanding eight columns at once would spill registers. */
#if defined(__riscv) && __riscv_xlen == 32
static __attribute__((noinline))
#else
static inline
#endif
void pair_sums(unsigned dot[4], const uint8_t *weights, const PackedInput *x, unsigned g)
{
    unsigned a=0,b=0,c=0,d=0;
    for (unsigned i=0; i<A7_GROUP/2; i+=8) {
        uint32_t p=0,q=0,r=0,s=0;
#if defined(__riscv) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
        for (unsigned j=i; j<i+8; ++j) {
            uint32_t pair=weights[j];
            uint32_t lanes=(pair & 15u) | ((pair & 240u) << 12);
            p+=lanes*x[0][g].pairs[j];
            q+=lanes*x[1][g].pairs[j];
            r+=lanes*x[2][g].pairs[j];
            s+=lanes*x[3][g].pairs[j];
        }
        a+=p>>16;
        b+=q>>16;
        c+=r>>16;
        d+=s>>16;
    }
    dot[0]=a; dot[1]=b; dot[2]=c; dot[3]=d;
}

static inline void dot4(float out[4], const CompactBlock *w, const PackedInput *x,
                        unsigned groups, const float *factors, const int *table)
{
    int64_t total[4] = {0};
    for (unsigned g=0; g<groups; ++g) {
        unsigned idx = (unsigned)w[g].maximum - A7_FIXED_MAXIMUM_FIRST;
        if (!w[g].maximum) continue;
        if (idx >= A7_FIXED_MAXIMUM_COUNT || table[idx] < 0) {
            /* The reference changes arithmetic for the entire row, not the
             * individual exceptional group. Discard partial sums as it does. */
            for (unsigned t=0; t<4; ++t)
                out[t] = a7_dot_compact_row(w,x[t],groups);
            return;
        }
        unsigned dot[4];
        pair_sums(dot,w[g].weights,x,g);
        for (unsigned t=0; t<4; ++t) {
            int centered = (int)dot[t] - x[t][g].sum_bias - 127*w[g].sum;
            int scaled = centered*x[t][g].fixed_scale;
            total[t] += (int64_t)scaled * table[idx];
        }
    }
    for (unsigned t=0; t<4; ++t) out[t] = (float)total[t]*factors[t];
}
#endif
