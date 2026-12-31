/* Use the same 160 loads and the same nine L1 lines by set and offset.
 * At the 4->5 threshold, only the upper address bits of lane 3 change.
 * The loop body does not touch an output or a stack slot between iterations. */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { PAGE = 4096, TIMES = 65536 };
_Alignas(PAGE) static uint32_t space[5][PAGE/sizeof(uint32_t)];
extern void repeat_group(const void *weight, const uint32_t *const x[4], unsigned repeats,
                         uint32_t result[4]);

static double seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts))
        abort();
    return (double)ts.tv_sec + 1.e-9*(double)ts.tv_nsec;
}

int main(void)
{
    if (sysconf(_SC_PAGESIZE) != PAGE || (uintptr_t)space % PAGE)
        return 2;
    const unsigned order[] = {3, 4, 5, 5, 4, 3};
    uint8_t *weight = (uint8_t *)space[0];
    uint32_t reference[4] = {0}, got[4];
    /* The weights occupy offsets 4..35, the activations occupy
       256..383, 512..639, 768..895, 1024..1151 in their respective pages. */
    for (unsigned j = 0; j < 32; ++j) {
        unsigned a = 1 + (j*13 + 6) % 15, b = 1 + (j*11 + 5) % 15;
        weight[4+j] = (uint8_t)(a | (b << 4));
        for (unsigned t = 0; t < 4; ++t) {
            unsigned x = (17*j + 38*t) % 255, y = (5*j + 21*t) % 255;
            for (unsigned p = 1; p <= 4; ++p)
                space[p][(t+1)*64+j] = (x << 16) | y;
            reference[t] += a*x + b*y;
        }
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("shape page_bytes=%u groups=%u loads_per_group=160\n", PAGE, TIMES);
    for (unsigned i = 0; i < sizeof(order)/sizeof(order[0]); ++i) {
        const uint32_t *ptrs[4];
        unsigned pages = order[i];
        for (unsigned t = 0; t < 4; ++t) {
            unsigned page = t+1 < pages ? t+1 : pages-1;
            ptrs[t] = &space[page][(t+1)*64];
            if ((uintptr_t)ptrs[t] % PAGE != (t+1)*256)
                return 3;
        }
        repeat_group(weight, ptrs, 8, got);
        if (memcmp(got, reference, sizeof(got)))
            return 4;
        memset(got, 0, sizeof(got));
        double start = seconds();
        repeat_group(weight, ptrs, TIMES, got);
        double elapsed = seconds() - start;
        if (memcmp(got, reference, sizeof(got)))
            return 5;
        printf("pages pass=%u count=%u elapsed=%.6f sums=%u,%u,%u,%u\n",
               1+i/3, pages, elapsed, got[0], got[1], got[2], got[3]);
    }
    puts("same arithmetic, page offsets and output sums");
    return 0;
}
