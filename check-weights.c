#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "stream.h"
#include "weights-check.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

enum { CHECK_ROWS = 128 };
static WeightSum sums[A7_CHECKS];
static _Alignas(4) uint8_t buffer[CHECK_ROWS * (A7_FFN / A7_GROUP) * sizeof(Q4Block)];

static unsigned collect(int fd, Tensor t, unsigned next, int compact)
{
    unsigned rows = t.rows ? t.rows : 1;
    unsigned stride = t.rows ? a7_stored_row_bytes(t.cols, compact) : t.cols * sizeof(uint16_t);
    for (unsigned first = 0; first < rows; first += CHECK_ROWS) {
        unsigned count = rows - first < CHECK_ROWS ? rows - first : CHECK_ROWS;
        if (a7_read(fd, buffer, (size_t)count * stride, t.offset + (uint64_t)first * stride)) {
            fprintf(stderr, "Cannot read weight bytes at offset %llu\n", (unsigned long long)t.offset);
            exit(EXIT_FAILURE);
        }
        for (unsigned i = 0; i < count; ++i)
            sums[next++] = a7_weight_sum(buffer + i * stride, stride);
    }
    return next;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL.a7q4 OUTPUT.sums\n", argv[0]);
        return EXIT_FAILURE;
    }
    int fd = open(argv[1], O_RDONLY);
    struct stat info;
    ModelHeader meta;
    if (fd < 0 || fstat(fd, &info) || a7_read(fd, &meta, sizeof(meta), 0)) {
        fputs("Cannot read A7 Qwen model header\n", stderr);
        return EXIT_FAILURE;
    }
    int compact = !memcmp(meta.magic, A7_COMPACT_MAGIC, sizeof(meta.magic));
    Layout model = a7_stored_layout(compact);
    if ((!compact && memcmp(meta.magic, A7_MAGIC, sizeof(meta.magic))) ||
        meta.length != model.end || meta.length != (uint64_t)info.st_size) {
        fputs("Invalid or incomplete A7 Qwen Q4 model\n", stderr);
        return EXIT_FAILURE;
    }
    unsigned next = collect(fd, model.final_norm, 0, compact);
    for (int l = 0; l < A7_LAYERS; ++l)
        for (int f = 0; f < VECTOR_COUNT; ++f)
            next = collect(fd, model.layer[l][f], next, compact);
    for (int l = 0; l < A7_LAYERS; ++l)
        for (int f = Q_WEIGHT; f < FIELD_COUNT; ++f)
            next = collect(fd, model.layer[l][f], next, compact);
    next = collect(fd, model.embedding, next, compact);
    close(fd);
    if (next != A7_CHECKS)
        return EXIT_FAILURE;
    CheckHeader header = {
        .source_header_hash = meta.source_header_hash,
        .table_sum = a7_weight_sum(sums, sizeof(sums)),
    };
    memcpy(header.magic, compact ? A7_COMPACT_CHECK_MAGIC : A7_CHECK_MAGIC, sizeof(header.magic));
    FILE *out = fopen(argv[2], "wbx");
    if (!out) {
        perror(argv[2]);
        return EXIT_FAILURE;
    }
    int ok = fwrite(&header, sizeof(header), 1, out) == 1 &&
        fwrite(sums, sizeof(sums), 1, out) == 1;
    if (fclose(out) || !ok) {
        unlink(argv[2]);
        fputs("Cannot write the complete checksum index\n", stderr);
        return EXIT_FAILURE;
    }
    printf("Indexed %u vectors and weight rows\n", next);
    return EXIT_SUCCESS;
}
