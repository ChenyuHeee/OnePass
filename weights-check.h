#ifndef A7_QWEN_WEIGHTS_CHECK_H
#define A7_QWEN_WEIGHTS_CHECK_H

#include "model.h"
#include <string.h>

enum {
    A7_VECTORS = 1 + A7_LAYERS * VECTOR_COUNT,
    A7_CHECKS = A7_VECTORS + A7_VOCAB +
        A7_LAYERS * (3 * A7_DIM + 2 * A7_KV + 2 * A7_FFN),
    A7_READ_ATTEMPTS = 5,
};

typedef struct {
    uint32_t a, b;
} WeightSum;

typedef struct {
    char magic[8];
    uint64_t source_header_hash;
    WeightSum table_sum;
} CheckHeader;

#define A7_CHECK_MAGIC "A7SUM\x01\0\0"
#define A7_COMPACT_CHECK_MAGIC "A7SUM\x02\0\0"
_Static_assert(sizeof(CheckHeader) == 24, "checksum file layout");

static inline WeightSum a7_weight_sum(const void *data, unsigned bytes)
{
    const uint8_t *p = __builtin_assume_aligned(data, 4);
    WeightSum sum = {0, 0};
    for (unsigned i = 0; i < bytes; i += 4) {
        uint32_t word;
        memcpy(&word, p + i, sizeof(word));
        sum.a += word;
        sum.b += sum.a;
    }
    return sum;
}

static inline int a7_same_sum(WeightSum a, WeightSum b)
{
    return a.a == b.a && a.b == b.b;
}

static inline int a7_check_rows(const void *data, const WeightSum *expected,
                                unsigned stride, unsigned rows)
{
    const uint8_t *row = data;
    for (unsigned i = 0; i < rows; ++i, row += stride)
        if (!a7_same_sum(a7_weight_sum(row, stride), expected[i]))
            return 0;
    return 1;
}

#endif
