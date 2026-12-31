#define _POSIX_C_SOURCE 200809L
#include "kernel.h"
#include "weights-check.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { ROWS = 256, MAX_GROUPS = A7_FFN / A7_GROUP, PASSES = 12 };
static _Alignas(64) Q4Block matrix[ROWS * MAX_GROUPS];
static Activation act[MAX_GROUPS];
static WeightSum sums[ROWS];
static float outputs[ROWS];
static float reference[ROWS];

static uint32_t rng = 0xf6a9e8b7;
static uint32_t next(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static __attribute__((noinline)) int checked(unsigned cols, unsigned block, float factor)
{
    unsigned groups = cols / A7_GROUP;
    unsigned stride = groups * sizeof(Q4Block);
    for (unsigned start = 0; start < ROWS; start += block) {
        unsigned count = ROWS - start < block ? ROWS - start : block;
        const Q4Block *weights = matrix + start * groups;
        if (!a7_check_rows(weights, sums + start, stride, count))
            return 1;
        for (unsigned i = 0; i < count; ++i)
            outputs[start+i] = a7_dot_row_fixed(weights + i * groups, act, groups, factor);
    }
    return 0;
}

int main(void)
{
    const unsigned widths[] = {896, 4864};
    const unsigned blocks[] = {256, 1, 2, 4, 8};
    for (unsigned w = 0; w < sizeof(widths)/sizeof(widths[0]); ++w) {
        unsigned cols = widths[w];
        unsigned groups = cols / A7_GROUP;
        float x[A7_FFN];
        for (unsigned i = 0; i < cols; ++i)
            x[i] = (float)((int)(next() % 10001) - 5000) * 0.0002f;
        float factor = a7_quantize(act, x, cols);
        for (unsigned i = 0; i < ROWS * groups; ++i) {
            Q4Block *q = matrix+i;
            q->scale = (float)(next() % 2000 + 1) * 0.00004f;
            q->sum = 0;
            for (unsigned j = 0; j < 32; ++j) {
                unsigned a = next() % 15 + 1, b = next() % 15 + 1;
                q->weights[j] = (uint8_t)(a | (b << 4));
                q->sum += (int)a + (int)b - 16;
            }
        }
        for (unsigned r = 0; r < ROWS; ++r)
            sums[r] = a7_weight_sum(matrix+r*groups, groups*sizeof(Q4Block));
        for (unsigned t = 0; t < sizeof(blocks)/sizeof(blocks[0]); ++t) {
            unsigned block = blocks[t];
            double start = now();
            for (unsigned pass = 0; pass < PASSES; ++pass)
                if (checked(cols,block,factor))
                    return EXIT_FAILURE;
            double seconds = now() - start;
            if (!t)
                memcpy(reference, outputs, sizeof(outputs));
            if (memcmp(reference, outputs, sizeof(outputs)))
                return EXIT_FAILURE;
            printf("width=%u verified rows before compute=%u %.5f s\n",cols,block,seconds);
        }
    }
    return EXIT_SUCCESS;
}
