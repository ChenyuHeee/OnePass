#define _POSIX_C_SOURCE 200809L
#include "kernel.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { ROWS = 320, MAX_GROUPS = A7_FFN / A7_GROUP, PASSES = 16 };
static Q4Block matrix[ROWS * MAX_GROUPS];
static Activation x[MAX_GROUPS];
static float results[4][ROWS];
static uint32_t weight_table[256];
static unsigned rng = 0x87654321;

static unsigned sample(unsigned n)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng % n;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static inline int fixed_weight(float value)
{
    union { float value; uint32_t bits; } scale = {.value = value};
    unsigned exponent = scale.bits >> 23;
    unsigned shift = 126 - exponent;
    uint32_t signif = (scale.bits & 0x7fffffu) | 0x800000u;
    return (int)((signif + (1u << (shift - 1))) >> shift);
}

static inline int single_dot(const Q4Block *w, const Activation *a, int table)
{
    if (!table)
        return a7_dot64(w, a);
    unsigned raw = 0;
    for (unsigned k = 0; k < 32; k += 8) {
        uint32_t p0 = weight_table[w->weights[k]] * a->pairs[k] +
                      weight_table[w->weights[k + 1]] * a->pairs[k + 1];
        uint32_t p1 = weight_table[w->weights[k + 2]] * a->pairs[k + 2] +
                      weight_table[w->weights[k + 3]] * a->pairs[k + 3];
        uint32_t p2 = weight_table[w->weights[k + 4]] * a->pairs[k + 4] +
                      weight_table[w->weights[k + 5]] * a->pairs[k + 5];
        uint32_t p3 = weight_table[w->weights[k + 6]] * a->pairs[k + 6] +
                      weight_table[w->weights[k + 7]] * a->pairs[k + 7];
        raw += (p0 + p1 + p2 + p3) >> 16;
    }
    return (int)raw - a->sum_bias - 127 * w->sum;
}

static inline void paired_dot(const Q4Block *w0, const Q4Block *w1, const Activation *a,
                              int table, int out[2])
{
    unsigned raw0 = 0, raw1 = 0;
    for (unsigned k = 0; k < 32; k += 8) {
        uint32_t p0 = 0, p1 = 0;
        for (unsigned i = k; i < k + 8; ++i) {
            uint32_t act = a->pairs[i];
            p0 += table ? weight_table[w0->weights[i]] * act : a7_pair_product(w0->weights[i], act);
            p1 += table ? weight_table[w1->weights[i]] * act : a7_pair_product(w1->weights[i], act);
        }
        raw0 += p0 >> 16;
        raw1 += p1 >> 16;
    }
    out[0] = (int)raw0 - a->sum_bias - 127 * w0->sum;
    out[1] = (int)raw1 - a->sum_bias - 127 * w1->sum;
}

#define NOINLINE __attribute__((noinline))
static NOINLINE void baseline(unsigned groups, float factor)
{
    for (unsigned row = 0; row < ROWS; ++row)
        results[0][row] = a7_dot_row_fixed(matrix + row * groups, x, groups, factor);
}

static NOINLINE void table_row(unsigned groups, float factor)
{
    for (unsigned row = 0; row < ROWS; ++row) {
        int64_t sum = 0;
        const Q4Block *w = matrix + row * groups;
        for (unsigned g = 0; g < groups; ++g) {
            int s = single_dot(w+g, x+g, 1) * x[g].fixed_scale;
            sum += (int64_t)s * fixed_weight(w[g].scale);
        }
        results[1][row] = (float)sum * factor;
    }
}

static inline void pair_rows(unsigned groups, float factor, int table)
{
    for (unsigned row = 0; row < ROWS; row += 2) {
        int64_t sum0 = 0, sum1 = 0;
        const Q4Block *w0 = matrix + row * groups;
        const Q4Block *w1 = w0 + groups;
        for (unsigned g = 0; g < groups; ++g) {
            int d[2];
            paired_dot(w0+g, w1+g, x+g, table, d);
            sum0 += (int64_t)(d[0] * x[g].fixed_scale) * fixed_weight(w0[g].scale);
            sum1 += (int64_t)(d[1] * x[g].fixed_scale) * fixed_weight(w1[g].scale);
        }
        results[table ? 3 : 2][row] = (float)sum0 * factor;
        results[table ? 3 : 2][row+1] = (float)sum1 * factor;
    }
}

static NOINLINE void pair(unsigned groups, float factor)
{
    pair_rows(groups, factor, 0);
}

static NOINLINE void pair_table(unsigned groups, float factor)
{
    pair_rows(groups, factor, 1);
}

static void pointer_chase(void)
{
    enum { LINE = 64, MAX_BYTES = 64 * 1024 };
    static _Alignas(64) unsigned cache[MAX_BYTES / sizeof(unsigned)];
    unsigned indices[MAX_BYTES / LINE];
    const unsigned sizes[] = {2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64};
    for (unsigned i = 0; i < sizeof(sizes)/sizeof(sizes[0]); ++i) {
        unsigned n = sizes[i] * 1024 / LINE;
        for (unsigned j = 0; j < n; ++j)
            indices[j] = j;
        for (unsigned j = n; j > 1; --j) {
            unsigned k = sample(j);
            unsigned tmp = indices[k];
            indices[k] = indices[j-1];
            indices[j-1] = tmp;
        }
        for (unsigned j = 0; j < n; ++j)
            cache[indices[j] * (LINE / sizeof(unsigned))] = indices[(j+1)%n] * (LINE / sizeof(unsigned));
        volatile unsigned *p = cache;
        unsigned index = 0;
        for (unsigned j = 0; j < 8*n; ++j)
            index = p[index];
        double start = now();
        for (unsigned j = 0; j < 200000; ++j)
            index = p[index];
        printf("cache %u KiB: %.2f ns/load (%u)\n", sizes[i], (now()-start)*1e9/200000, index);
    }
}

int main(void)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    pointer_chase();
    for (unsigned i = 0; i < 256; ++i)
        weight_table[i] = (i & 15u) | ((i & 240u) << 12);
    float data[A7_FFN];
    for (unsigned i = 0; i < A7_FFN; ++i)
        data[i] = ((int)sample(20001) - 10000) * 0.0001f;
    float factor = a7_quantize(x, data, A7_FFN);
    for (unsigned i = 0; i < ROWS * MAX_GROUPS; ++i) {
        Q4Block *w = matrix + i;
        w->scale = (float)(1 + sample(2000)) * 0.00005f;
        for (unsigned j = 0; j < 32; ++j) {
            unsigned a = 1 + sample(15), b = 1 + sample(15);
            w->weights[j] = (uint8_t)(a | (b << 4));
            w->sum += (int)a + (int)b - 16;
        }
    }
    for (unsigned g = 14; g <= 76; g += 62) {
        void (*kernels[])(unsigned, float) = {baseline,table_row,pair,pair_table};
        const char *names[] = {"scalar packed", "table", "paired rows", "paired rows table"};
        for (unsigned i = 0; i < 4; ++i) {
            double start = now();
            for (unsigned pass = 0; pass < PASSES; ++pass)
                kernels[i](g, factor);
            printf("width=%u %-18s %.6f s\n",g*64,names[i],now()-start);
            for (unsigned row = 0; row < ROWS; ++row)
                if (results[i][row] != results[0][row]) {
                    printf("mismatch at row %u\n",row);
                    return EXIT_FAILURE;
                }
        }
    }
}
