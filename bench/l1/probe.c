/* In-memory kernel experiment. No model, SD, or timing of input generation.
 * Always compare the full output buffer to independent single-token dots. */
#define _POSIX_C_SOURCE 200809L
#include "window.h"
#include <stdio.h>
#include <time.h>

enum { N = 64, ROWS = 96, MAX_G = A7_FFN/A7_GROUP };
static _Alignas(64) PackedInput x[N];
static _Alignas(64) CompactBlock w[ROWS*MAX_G];
static int table[A7_FIXED_MAXIMUM_COUNT];
static float factors[N], single[N][ROWS], result[N][ROWS];
static unsigned state = 8317;

static unsigned draw(void)
{
    state = state*1664525u + 1013904223u;
    return state >> 8;
}

static void prepare(unsigned groups)
{
    float in[A7_FFN];
    a7_init_compact_q24(table);
    for (unsigned t = 0; t < N; ++t) {
        for (unsigned j = 0; j < groups*A7_GROUP; ++j)
            in[j] = ((int)(draw()%16385) - 8192) * 0x1p-11f;
        factors[t] = a7_quantize(x[t], in, groups*A7_GROUP);
    }
    for (unsigned i = 0; i < ROWS*groups; ++i) {
        CompactBlock *p = w+i;
        p->maximum = (uint16_t)(121*128 + draw()%512);
        p->sum = 0;
        for (unsigned j = 0; j < A7_GROUP/2; ++j) {
            unsigned lo = draw()%15 + 1, hi = draw()%15 + 1;
            p->sum += (int)(lo + hi) - 16;
            p->weights[j] = (uint8_t)(lo | (hi<<4));
        }
    }
}

static int check_tails(unsigned groups)
{
    for (unsigned rows = 1; rows <= window_rows(groups); ++rows) {
        for (unsigned variation = 0; variation < 5; ++variation) {
            unsigned index = (rows-1)*groups + (variation == 3 ? K_GROUPS : groups-1);
            uint16_t saved = w[index].maximum;
            const uint16_t maximum[5] = {saved, 0, 100*128, 130*128, 112*128};
            w[index].maximum = maximum[variation];
            float trial[SHORT_ROWS][4];
            window4(trial, w, x, groups, rows, factors, table);
            for (unsigned r = 0; r < rows; ++r) {
                for (unsigned t = 0; t < 4; ++t) {
                    float want = a7_dot_compact_row_fixed(w+r*groups, x[t], groups, factors[t], table);
                    if (!isfinite(want) || memcmp(&trial[r][t], &want, sizeof(float)))
                        return -1;
                }
            }
            w[index].maximum = saved;
        }
    }
    return 0;
}

static void run(unsigned groups, unsigned method)
{
    unsigned stride = method ? window_rows(groups) : 4;
    for (unsigned r = 0; r < ROWS; r += stride) {
        for (unsigned t = 0; t < N; t += 4) {
            if (method == 2) {
                float block[SHORT_ROWS][4];
                window4(block, w+r*groups, x+t, groups, stride, factors+t, table);
                for (unsigned i = 0; i < stride; ++i)
                    for (unsigned j = 0; j < 4; ++j)
                        result[t+j][r+i] = block[i][j];
            } else {
                for (unsigned i = 0; i < stride; ++i) {
                    float v[4];
                    dot4(v, w+(r+i)*groups, x+t, groups, factors+t, table);
                    for (unsigned j = 0; j < 4; ++j)
                        result[t+j][r+i] = v[j];
                }
            }
        }
    }
}

static double seconds(void)
{
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC, &stamp))
        abort();
    return (double)stamp.tv_sec + (double)stamp.tv_nsec * 1.e-9;
}

int main(void)
{
    const unsigned widths[2] = {A7_DIM, A7_FFN};
    const unsigned order[6] = {0, 1, 2, 2, 1, 0};
    const char *names[3] = {"whole", "rows", "window"};
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("shape tokens=%u rows=%u seed=%u\n", N, ROWS, state);
    for (unsigned width = 0; width < 2; ++width) {
        unsigned g = widths[width]/A7_GROUP;
        prepare(g);
        if (check_tails(g))
            return 2;
        for (unsigned r = 0; r < ROWS; ++r)
            for (unsigned t = 0; t < N; ++t)
                single[t][r] = a7_dot_compact_row_fixed(w+r*g, x[t], g, factors[t], table);
        for (unsigned i = 0; i < 6; ++i) {
            unsigned method = order[i];
            memset(result, 0, sizeof(result));
            double start = seconds();
            run(g, method);
            double elapsed = seconds() - start;
            if (memcmp(single, result, sizeof(result)))
                return 3;
            uint32_t sum = 0;
            for (unsigned t = 0; t < N; ++t)
                for (unsigned r = 0; r < ROWS; ++r) {
                    uint32_t bits;
                    memcpy(&bits, &result[t][r], sizeof(bits));
                    sum = sum*33u + bits;
                }
            printf("probe width=%u pass=%u method=%s elapsed=%.6f sum=%08x\n",
                   widths[width], 1 + i/3, names[method], elapsed, sum);
        }
    }
    puts("verified scalar comparison, row tails, zero scale and whole-row fallback");
    return 0;
}
