#ifndef A7_QWEN_KERNEL_H
#define A7_QWEN_KERNEL_H

#include "compact.h"

#include <math.h>

typedef struct {
    uint32_t pairs[A7_GROUP / 2];
    float scale;
    int sum_bias;
    int fixed_scale;
} Activation;

static inline float a7_quantize(Activation *dst, const float *src, unsigned cols)
{
    float max_scale = 0.0f;
    for (unsigned group = 0; group < cols / A7_GROUP; ++group, src += A7_GROUP) {
        Activation *a = &dst[group];
        float max = 0.0f;
        for (unsigned i = 0; i < A7_GROUP; ++i) {
            float value = fabsf(src[i]);
            if (!isfinite(value))
                return NAN;
            if (value > max)
                max = value;
        }
        float inverse = max > 0.0f ? 127.0f / max : 0.0f;
        if (!isfinite(inverse))
            return NAN;
        a->scale = max * (1.0f / 127.0f);
        if (a->scale > max_scale)
            max_scale = a->scale;
        int sum = 0;
        for (unsigned i = 0; i < A7_GROUP / 2; ++i) {
            int x = (int)(src[2 * i] * inverse + 127.5f);
            int y = (int)(src[2 * i + 1] * inverse + 127.5f);
            a->pairs[i] = (uint32_t)y | ((uint32_t)x << 16);
            sum += x + y;
        }
        a->sum_bias = 8 * sum;
    }
    float multiplier = max_scale > 0.0f ? 16384.0f / max_scale : 0.0f;
    if (!isfinite(multiplier))
        return NAN;
    for (unsigned g = 0; g < cols / A7_GROUP; ++g)
        dst[g].fixed_scale = (int)(dst[g].scale * multiplier + 0.5f);
    return max_scale * 0x1p-38f;
}

#ifndef A7_USE_LANE_TABLE
#define A7_USE_LANE_TABLE 0
#endif

#if A7_USE_LANE_TABLE
/* The RV32 core has no bit-manipulation extension. A 1 KiB lookup replaces
 * nibble extraction and expansion with a load from a small read-only table. */
#define A7_WEIGHT_LANES(high) \
    ((high) << 16) + 0,  ((high) << 16) + 1,  ((high) << 16) + 2,  ((high) << 16) + 3, \
    ((high) << 16) + 4,  ((high) << 16) + 5,  ((high) << 16) + 6,  ((high) << 16) + 7, \
    ((high) << 16) + 8,  ((high) << 16) + 9,  ((high) << 16) + 10, ((high) << 16) + 11, \
    ((high) << 16) + 12, ((high) << 16) + 13, ((high) << 16) + 14, ((high) << 16) + 15

static _Alignas(64) const uint32_t a7_weight_lanes[256] = {
    A7_WEIGHT_LANES(0), A7_WEIGHT_LANES(1), A7_WEIGHT_LANES(2), A7_WEIGHT_LANES(3),
    A7_WEIGHT_LANES(4), A7_WEIGHT_LANES(5), A7_WEIGHT_LANES(6), A7_WEIGHT_LANES(7),
    A7_WEIGHT_LANES(8), A7_WEIGHT_LANES(9), A7_WEIGHT_LANES(10), A7_WEIGHT_LANES(11),
    A7_WEIGHT_LANES(12), A7_WEIGHT_LANES(13), A7_WEIGHT_LANES(14), A7_WEIGHT_LANES(15),
};
#undef A7_WEIGHT_LANES
#endif

static inline uint32_t a7_pair_product(uint8_t weights, uint32_t activations)
{
#if A7_USE_LANE_TABLE
    uint32_t lanes = a7_weight_lanes[weights];
#else
    uint32_t lanes = (weights & 15u) | ((weights & 240u) << 12);
#endif
    return lanes * activations;
}

/*
 * Reversing the activation lanes puts the two desired products in bits 16–31.
 * Each carry-free subtotal contains eight pairs: even the largest sum in the
 * low lane is 8 * 15 * 254, and the middle lane is at most twice that.
 */
static inline int a7_dot64_weights(const uint8_t *weights, int sum, const Activation *x)
{
    unsigned raw = 0;
    for (unsigned i = 0; i < A7_GROUP / 2; i += 8) {
        uint32_t p0 = a7_pair_product(weights[i], x->pairs[i]) +
                      a7_pair_product(weights[i + 1], x->pairs[i + 1]);
        uint32_t p1 = a7_pair_product(weights[i + 2], x->pairs[i + 2]) +
                      a7_pair_product(weights[i + 3], x->pairs[i + 3]);
        uint32_t p2 = a7_pair_product(weights[i + 4], x->pairs[i + 4]) +
                      a7_pair_product(weights[i + 5], x->pairs[i + 5]);
        uint32_t p3 = a7_pair_product(weights[i + 6], x->pairs[i + 6]) +
                      a7_pair_product(weights[i + 7], x->pairs[i + 7]);
        raw += (p0 + p1 + p2 + p3) >> 16;
    }
    return (int)raw - x->sum_bias - 127 * sum;
}

static inline int a7_dot64(const Q4Block *w, const Activation *x)
{
    return a7_dot64_weights(w->weights, w->sum, x);
}

static inline float a7_dot_compact_row(const CompactBlock *w, const Activation *x, unsigned groups)
{
    float sum = 0.0f;
    for (unsigned g = 0; g < groups; ++g)
        sum += (float)a7_dot64_weights(w[g].weights, w[g].sum, &x[g]) *
               (a7_compact_scale(w[g].maximum) * x[g].scale);
    return sum;
}

static inline int a7_q24(uint32_t bits, unsigned exponent)
{
    unsigned shift = 126 - exponent;
    uint32_t significand = (bits & 0x7fffffu) | 0x800000u;
    return (int)((significand + (1u << (shift - 1))) >> shift);
}

enum {
    A7_FIXED_MAXIMUM_FIRST = 113 * 128,
    A7_FIXED_MAXIMUM_COUNT = (129 - 113) * 128,
};

static inline void a7_init_compact_q24(int *table)
{
    for (unsigned i = 0; i < A7_FIXED_MAXIMUM_COUNT; ++i) {
        uint32_t bits = a7_compact_scale_bits((uint16_t)(A7_FIXED_MAXIMUM_FIRST + i));
        unsigned exponent = bits >> 23;
        table[i] = exponent >= 111 && exponent <= 125 ? a7_q24(bits, exponent) : -1;
    }
}

static inline float a7_dot_row(const Q4Block *w, const Activation *x, unsigned groups)
{
    float sum = 0.0f;
    for (unsigned g = 0; g < groups; ++g)
        sum += (float)a7_dot64(&w[g], &x[g]) * (w[g].scale * x[g].scale);
    return sum;
}

/*
 * Round the activation scales relative to the vector's largest scale (14
 * fractional bits). Convert each positive float weight scale directly to
 * Q24 from its IEEE bits. The worst supported sum fits in int64_t even for
 * the 76 groups in a down-projection row. Float fallback covers exceptional
 * weight scales without reducing their precision.
 */
static inline float a7_dot_row_fixed(const Q4Block *w, const Activation *x,
                                     unsigned groups, float factor)
{
    int64_t sum = 0;
    for (unsigned g = 0; g < groups; ++g) {
        union { float value; uint32_t bits; } scale = {.value = w[g].scale};
        unsigned exponent = scale.bits >> 23;
        if (exponent < 111 || exponent > 125) {
            if (!scale.bits)
                continue;
            return a7_dot_row(w, x, groups);
        }
        int w_fixed = a7_q24(scale.bits, exponent);
        int scaled_dot = a7_dot64(&w[g], &x[g]) * x[g].fixed_scale;
        sum += (int64_t)scaled_dot * w_fixed;
    }
    return (float)sum * factor;
}

static inline float a7_dot_compact_row_fixed(const CompactBlock *w, const Activation *x,
                                             unsigned groups, float factor, const int *scale_table)
{
    int64_t sum = 0;
    for (unsigned g = 0; g < groups; ++g) {
        unsigned index = (unsigned)w[g].maximum - A7_FIXED_MAXIMUM_FIRST;
        if (index >= A7_FIXED_MAXIMUM_COUNT) {
            if (!w[g].maximum)
                continue;
            return a7_dot_compact_row(w, x, groups);
        }
        int w_fixed = scale_table[index];
        if (w_fixed < 0)
            return a7_dot_compact_row(w, x, groups);
        int scaled_dot = a7_dot64_weights(w[g].weights, w[g].sum, &x[g]) * x[g].fixed_scale;
        sum += (int64_t)scaled_dot * w_fixed;
    }
    return (float)sum * factor;
}

static inline void a7_unpack_group(float *dst, const uint8_t *weights, float scale)
{
    for (unsigned i = 0; i < A7_GROUP / 2; ++i) {
        dst[2 * i] = ((int)(weights[i] & 15u) - 8) * scale;
        dst[2 * i + 1] = ((int)(weights[i] >> 4) - 8) * scale;
    }
}

static inline void a7_unpack_row(float *dst, const Q4Block *src, unsigned cols)
{
    for (unsigned g = 0; g < cols / A7_GROUP; ++g, dst += A7_GROUP)
        a7_unpack_group(dst, src[g].weights, src[g].scale);
}

static inline void a7_unpack_compact_row(float *dst, const CompactBlock *src, unsigned cols)
{
    for (unsigned g = 0; g < cols / A7_GROUP; ++g, dst += A7_GROUP)
        a7_unpack_group(dst, src[g].weights, a7_compact_scale(src[g].maximum));
}

#endif
