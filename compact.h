#ifndef A7_QWEN_COMPACT_H
#define A7_QWEN_COMPACT_H

#include "model.h"

#include <string.h>

enum { A7_BF16_INF = 0x7f80 };

extern const float a7_compact_mantissa[128];

/* Rescaling a normal FP32 value by a power of two only changes its exponent. */
static inline uint32_t a7_compact_scale_bits(uint16_t max)
{
    if (max >= A7_BF16_INF)
        return UINT32_MAX;
    const uint32_t exponent = (uint32_t)(max & 0x7f80u) << 16;
    union { float f; uint32_t u; } value;
    if (exponent < (4u << 23))
        value.f = a7_bf16(max) / 7.0f;
    else {
        value.f = a7_compact_mantissa[max & 127u];
        value.u += exponent - (127u << 23);
    }
    return value.u;
}

static inline float a7_compact_scale(uint16_t max)
{
    union { uint32_t u; float f; } value = {.u = a7_compact_scale_bits(max)};
    return value.f;
}

static inline int a7_pack_lossless(CompactBlock *out, const Q4Block *in)
{
    union { float f; uint32_t u; } expanded = {.f = in->scale * 7.0f};
    union { float f; uint32_t u; } original = {.f = in->scale};
    uint16_t maximum = (uint16_t)((expanded.u + 0x7fffu + ((expanded.u >> 16) & 1u)) >> 16);
    if (in->reserved || maximum >= A7_BF16_INF ||
        a7_compact_scale_bits(maximum) != original.u)
        return -1;
    out->maximum = maximum;
    out->sum = in->sum;
    memcpy(out->weights, in->weights, sizeof(out->weights));
    return 0;
}

static inline int a7_expand_lossless(Q4Block *out, const CompactBlock *in)
{
    if (in->maximum >= A7_BF16_INF)
        return -1;
    out->scale = a7_compact_scale(in->maximum);
    out->sum = in->sum;
    out->reserved = 0;
    memcpy(out->weights, in->weights, sizeof(out->weights));
    return 0;
}

#endif
