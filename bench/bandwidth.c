#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { MIB = 1024 * 1024, COPY_MIB = 8, SD_MIB = 32, TILE = 512 * 1024 };

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 1;
    uint8_t *src = aligned_alloc(64, COPY_MIB * MIB);
    uint8_t *dst = aligned_alloc(64, COPY_MIB * MIB);
    if (!src || !dst)
        return 1;
    for (unsigned i = 0; i < COPY_MIB * MIB; ++i) {
        src[i] = (uint8_t)(i ^ (i >> 7));
        dst[i] = 0;
    }
    double start = now();
    for (int pass = 0; pass < 4; ++pass) {
        memcpy(dst, src, COPY_MIB * MIB);
        __asm__ volatile ("" : : "r"(dst) : "memory");
    }
    double elapsed = now() - start;
    printf("DDR CPU memcpy %d MiB, %.3f s, %.2f MiB/s, compare=%s\n",
           4 * COPY_MIB, elapsed, 4 * COPY_MIB / elapsed,
           memcmp(dst, src, COPY_MIB * MIB) ? "different" : "equal");
    free(src);
    free(dst);

    int fd = open(argv[1], O_RDONLY);
    uint8_t *sd = aligned_alloc(64, TILE);
    const off_t offset = 256 * (off_t)MIB;
    if (fd < 0 || !sd || posix_fadvise(fd, offset, SD_MIB * MIB, POSIX_FADV_DONTNEED))
        return 1;
    for (unsigned i = 0; i < TILE; i += 4096)
        sd[i] = 1;
    start = now();
    for (off_t i = 0; i < SD_MIB * (off_t)MIB; i += TILE)
        if (pread(fd, sd, TILE, offset + i) != TILE)
            return 1;
    elapsed = now() - start;
    printf("SD cold pread %d MiB, %.3f s, %.2f MiB/s\n", SD_MIB, elapsed, SD_MIB / elapsed);
    close(fd);
    free(sd);
    return 0;
}
