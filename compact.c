#include "compact.h"

/* FP32 scales for the 128 BF16 mantissas at exponent 127. */
#define A7_SCALE(m) ((128.0f + (m)) / 896.0f)
#define A7_SCALE_8(m) A7_SCALE(m), A7_SCALE(m + 1), A7_SCALE(m + 2), A7_SCALE(m + 3), \
                      A7_SCALE(m + 4), A7_SCALE(m + 5), A7_SCALE(m + 6), A7_SCALE(m + 7)

const float a7_compact_mantissa[128] = {
    A7_SCALE_8(0), A7_SCALE_8(8), A7_SCALE_8(16), A7_SCALE_8(24),
    A7_SCALE_8(32), A7_SCALE_8(40), A7_SCALE_8(48), A7_SCALE_8(56),
    A7_SCALE_8(64), A7_SCALE_8(72), A7_SCALE_8(80), A7_SCALE_8(88),
    A7_SCALE_8(96), A7_SCALE_8(104), A7_SCALE_8(112), A7_SCALE_8(120),
};
