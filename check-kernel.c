#include "kernel.h"
#include "stream.h"

#include <stdio.h>
#include <stdlib.h>

enum { ROWS = 512, GROUPS = A7_FFN / A7_GROUP, ITERATIONS = 24 };

static uint32_t rng = 0x1a2b3c4d;

static unsigned sample(unsigned n)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng % n;
}

static int scalar(const Q4Block *w, const Activation *x)
{
    int sum = 0;
    for (unsigned k = 0; k < A7_GROUP / 2; ++k) {
        unsigned pair = x->pairs[k];
        sum += ((int)(w->weights[k] & 15u) - 8) * ((int)(pair >> 16) - 127);
        sum += ((int)(w->weights[k] >> 4) - 8) * ((int)(pair & 255u) - 127);
    }
    return sum;
}

static double benchmark(const Q4Block *matrix, const Activation *x, float factor, int fixed)
{
    volatile float result = 0.0f;
    double start = a7_time();
    for (int pass = 0; pass < ITERATIONS; ++pass)
        for (int row = 0; row < ROWS; ++row) {
            const Q4Block *w = matrix + row * GROUPS;
            result += fixed ? a7_dot_row_fixed(w, x, GROUPS, factor) : a7_dot_row(w, x, GROUPS);
        }
    printf("%s: %.6f s (checksum %.5f)\n", fixed ? "fixed scales" : "float scales",
           a7_time() - start, (double)result);
    return result;
}

int main(void)
{
    for (unsigned maximum = 0; maximum < A7_BF16_INF; ++maximum) {
        Q4Block original = {.scale = a7_bf16((uint16_t)maximum) / 7.0f};
        Q4Block roundtrip;
        CompactBlock compact;
        if (a7_pack_lossless(&compact, &original) || compact.maximum != maximum ||
            a7_expand_lossless(&roundtrip, &compact) ||
            memcmp(&original, &roundtrip, sizeof(original))) {
            fprintf(stderr, "compact scale did not round-trip at BF16 bits %u\n", maximum);
            return EXIT_FAILURE;
        }
    }

    Q4Block *matrix = malloc(ROWS * GROUPS * sizeof(*matrix));
    if (!matrix)
        return EXIT_FAILURE;
    Activation x[GROUPS];
    float data[A7_FFN];
    for (int i = 0; i < A7_FFN; ++i)
        data[i] = ((int)sample(20001) - 10000) * 0.0001f;
    data[0] = 1.0f;
    data[1] = -1.0f;
    float factor = a7_quantize(x, data, A7_FFN);
    float largest_error = 0.0f;

    for (int row = 0; row < ROWS; ++row) {
        Q4Block *w = matrix + row * GROUPS;
        float magnitude = 0.0f;
        for (int g = 0; g < GROUPS; ++g) {
            w[g] = (Q4Block){.scale = (float)(1 + sample(2000)) * 0.00005f};
            for (int i = 0; i < A7_GROUP / 2; ++i) {
                unsigned a = sample(15) + 1;
                unsigned b = sample(15) + 1;
                w[g].weights[i] = (uint8_t)(a | (b << 4));
                w[g].sum += (int16_t)((int)(a + b) - 16);
            }
            int expected = scalar(&w[g], &x[g]);
            if (a7_dot64(&w[g], &x[g]) != expected) {
                fprintf(stderr, "packed dot differs from scalar dot at row %d group %d\n", row, g);
                return EXIT_FAILURE;
            }
            magnitude += fabsf((float)expected * w[g].scale * x[g].scale);
        }
        float exact = a7_dot_row(w, x, GROUPS);
        float fixed = a7_dot_row_fixed(w, x, GROUPS, factor);
        float error = fabsf(fixed - exact) / (magnitude + 1e-6f);
        if (error > largest_error)
            largest_error = error;
        if (error > 0.001f) {
            fprintf(stderr, "fixed-point error exceeds tolerance at row %d\n", row);
            return EXIT_FAILURE;
        }
    }

    Q4Block dense = {.scale = 1.0f, .sum = 7 * A7_GROUP};
    Activation high = {.sum_bias = 8 * 254 * A7_GROUP};
    for (int i = 0; i < A7_GROUP / 2; ++i) {
        dense.weights[i] = 255;
        high.pairs[i] = 254u | (254u << 16);
    }
    if (a7_dot64(&dense, &high) != 127 * 7 * A7_GROUP) {
        fputs("packed product overflowed at maximum inputs\n", stderr);
        return EXIT_FAILURE;
    }
    matrix[0].scale = 1e-8f;
    if (a7_dot_row_fixed(matrix, x, GROUPS, factor) != a7_dot_row(matrix, x, GROUPS)) {
        fputs("exceptional scale fallback changed the score\n", stderr);
        return EXIT_FAILURE;
    }
    matrix[0].scale = 0.05f;

    printf("checked %u exact int4/int8 dots, max normalized scale error %.8f\n",
           ROWS * GROUPS, (double)largest_error);
    benchmark(matrix, x, factor, 0);
    benchmark(matrix, x, factor, 1);
    free(matrix);
    return EXIT_SUCCESS;
}
