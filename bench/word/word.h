#ifndef A7_WORD_H
#define A7_WORD_H

#include "kernel.h"
#include <stddef.h>

/* A checked compact group begins with four header bytes, followed by eight
 * words of eight nibbles each. Keep the file and all fallback bytes unchanged. */
_Static_assert(sizeof(CompactBlock)==36 && offsetof(CompactBlock,weights)==4 &&
               A7_GROUP==64, "Q4C geometry");

static inline uint32_t word_four(const uint8_t *src, const uint32_t *pairs)
{
    uint32_t w;
    /* Callers guarantee 4-byte alignment for checked rows, including
       split rows joined 8 bytes at a time. memcpy preserves strict aliasing. */
    memcpy(&w,__builtin_assume_aligned(src,4),sizeof(w));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    w=__builtin_bswap32(w);
#endif
    const uint32_t mask=0x000f000fu;
    uint32_t a=((w     )&mask)*pairs[0];
    uint32_t b=((w>> 4 )&mask)*pairs[1];
    uint32_t c=((w>> 8 )&mask)*pairs[2];
    uint32_t d=((w>>12 )&mask)*pairs[3];
    return (a+b)+(c+d);
}

static inline int word_centered(const CompactBlock *w, const Activation *a)
{
    unsigned raw=0;
    for (unsigned i=0; i<32; i+=8) {
        uint32_t lo=word_four(w->weights+i,   a->pairs+i);
        uint32_t hi=word_four(w->weights+i+4, a->pairs+i+4);
        /* Fold only after two words. Low lane <=30480, middle <=60960. */
        raw+=(lo+hi)>>16;
    }
    return (int)raw-a->sum_bias-127*w->sum;
}

static inline float word_float(const CompactBlock *w, const Activation *a, unsigned groups)
{
    float sum=0.0f;
    for (unsigned g=0; g<groups; ++g)
        sum+=(float)word_centered(w+g,a+g)*(a7_compact_scale(w[g].maximum)*a[g].scale);
    return sum;
}

static inline float word_fixed(const CompactBlock *w, const Activation *a, unsigned groups,
                               float factor, const int *table)
{
    int64_t sum=0;
    for (unsigned g=0; g<groups; ++g) {
        unsigned idx=(unsigned)w[g].maximum-A7_FIXED_MAXIMUM_FIRST;
        if (!w[g].maximum) continue;
        if (idx>=A7_FIXED_MAXIMUM_COUNT || table[idx]<0)
            return word_float(w,a,groups);
        int scaled=word_centered(w+g,a+g)*a[g].fixed_scale;
        sum+=(int64_t)scaled*table[idx];
    }
    return (float)sum*factor;
}
#endif
