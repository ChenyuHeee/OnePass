/* A cache-set bound, not a cache hint. geometry.py proves the sizes below.
 * Work on at most five groups from each of four separate input records.
 * Never spill a partial sum to FP32 or change a row's reduction order. */
#ifndef A7_PREFILL_WINDOW
#define A7_PREFILL_WINDOW
#include "dot4.h"

enum { K_GROUPS = 5, SHORT_ROWS = 8, LONG_ROWS = 3 };
_Static_assert(sizeof(Activation) == 140 && sizeof(PackedInput) == 10640, "input pitch");
_Static_assert(sizeof(CompactBlock) == 36 && A7_GROUP == 64, "group pitch");
_Static_assert(A7_DIM == 896 && A7_FFN == 4864, "row sizes");

static inline unsigned window_rows(unsigned groups)
{
    return groups == A7_DIM/A7_GROUP ? SHORT_ROWS : LONG_ROWS;
}

static void window4(float out[][4], const CompactBlock *w, const PackedInput *x, unsigned groups,
                    unsigned rows, const float *factors, const int *table)
{
    int64_t total[SHORT_ROWS][4] = {{0}};
    unsigned slow = 0;
    if (!groups || groups > A7_FFN/A7_GROUP || rows > window_rows(groups))
        abort();
    for (unsigned k = 0; k < groups; k += K_GROUPS) {
        unsigned count = groups - k > K_GROUPS ? K_GROUPS : groups - k;
        for (unsigned r = 0; r < rows; ++r) {
            if (slow & (1u << r))
                continue;
            const CompactBlock *part = w + r*groups + k;
#ifdef RV32_FOUR
            unsigned raw[K_GROUPS][4];
            /* The leaf routine takes the address of the first group and
             * computes the three other addresses using the unchanged pitch.
             * No PackedInput object at this interior address is accessed by C. */
            const void *start = &x[0][k];
            a7_raw_four(part, start, count, raw);
#endif
            for (unsigned j = 0; j < count; ++j) {
                if (!part[j].maximum)
                    continue;
                unsigned idx = (unsigned)part[j].maximum - A7_FIXED_MAXIMUM_FIRST;
                if (idx >= A7_FIXED_MAXIMUM_COUNT || table[idx] < 0) {
                    slow |= 1u << r;
                    break;
                }
                int scale = table[idx];
                for (unsigned t = 0; t < 4; ++t) {
                    const Activation *a = &x[t][k+j];
#ifdef RV32_FOUR
                    int dot = (int)raw[j][t] - a->sum_bias - 127*part[j].sum;
#else
                    int dot = a7_dot64_weights(part[j].weights, part[j].sum, a);
#endif
                    int scaled = dot * a->fixed_scale;
                    total[r][t] += (int64_t)scaled * scale;
                }
            }
        }
    }
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned t = 0; t < 4; ++t)
            out[r][t] = (slow & (1u << r)) ? a7_dot_compact_row(w+r*groups, x[t], groups)
                                           : (float)total[r][t] * factors[t];
}
#endif
