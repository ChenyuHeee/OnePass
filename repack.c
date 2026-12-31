#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "compact.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { BATCH_BLOCKS = 8192 };
static Q4Block original[BATCH_BLOCKS];
static CompactBlock compact[BATCH_BLOCKS];
static const char *incomplete;

static void fail(const char *reason)
{
    fprintf(stderr, "repack: %s\n", reason);
    exit(EXIT_FAILURE);
}

static void cleanup(void)
{
    if (incomplete)
        unlink(incomplete);
}

static void put(FILE *file, const void *data, size_t size, size_t n)
{
    if (fwrite(data, size, n, file) != n)
        fail("could not write output");
}

static void convert(FILE *in, FILE *out, Tensor source, Tensor target, int expand)
{
    static const uint8_t zero[A7_PAGE];
    off_t out_pos = ftello(out);
    if (out_pos < 0 || (uint64_t)out_pos > target.offset ||
        target.offset - (uint64_t)out_pos >= A7_PAGE ||
        fseeko(in, (off_t)source.offset, SEEK_SET))
        fail("invalid tensor position");
    put(out, zero, 1, (size_t)(target.offset - (uint64_t)out_pos));

    size_t left = (size_t)source.rows * (source.cols / A7_GROUP);
    while (left) {
        size_t n = left > BATCH_BLOCKS ? BATCH_BLOCKS : left;
        if (expand) {
            if (fread(compact, sizeof(*compact), n, in) != n)
                fail("short compact weight tensor");
            for (size_t i = 0; i < n; ++i)
                if (a7_expand_lossless(&original[i], &compact[i]))
                    fail("compact scale is invalid");
            put(out, original, sizeof(*original), n);
        } else {
            if (fread(original, sizeof(*original), n, in) != n)
                fail("short original weight tensor");
            for (size_t i = 0; i < n; ++i)
                if (a7_pack_lossless(&compact[i], &original[i]))
                    fail("scale cannot be represented without changing its value");
            put(out, compact, sizeof(*compact), n);
        }
        left -= n;
    }
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s INPUT OUTPUT\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE *in = fopen(argv[1], "rb");
    if (!in) {
        perror(argv[1]);
        return EXIT_FAILURE;
    }
    struct stat info;
    ModelHeader header;
    if (fstat(fileno(in), &info) || fread(&header, sizeof(header), 1, in) != 1)
        fail("could not read model header");
    int expand = !memcmp(header.magic, A7_COMPACT_MAGIC, sizeof(header.magic));
    if (!expand && memcmp(header.magic, A7_MAGIC, sizeof(header.magic)))
        fail("unknown model format");
    Layout from = a7_stored_layout(expand), to = a7_stored_layout(!expand);
    if (header.length != from.end || (uint64_t)info.st_size != from.end)
        fail("model length is invalid");

    FILE *out = fopen(argv[2], "wbx");
    if (!out) {
        perror(argv[2]);
        return EXIT_FAILURE;
    }
    incomplete = argv[2];
    atexit(cleanup);
    memcpy(header.magic, expand ? A7_MAGIC : A7_COMPACT_MAGIC, sizeof(header.magic));
    header.length = to.end;
    put(out, &header, sizeof(header), 1);

    static uint8_t vectors[A7_PAGE];
    size_t left = (size_t)from.matrix_begin - sizeof(header);
    while (left) {
        size_t n = left > sizeof(vectors) ? sizeof(vectors) : left;
        if (fread(vectors, 1, n, in) != n)
            fail("short model vector region");
        put(out, vectors, 1, n);
        left -= n;
    }
    for (int layer = 0; layer < A7_LAYERS; ++layer)
        for (int field = Q_WEIGHT; field < FIELD_COUNT; ++field)
            convert(in, out, from.layer[layer][field], to.layer[layer][field], expand);
    convert(in, out, from.embedding, to.embedding, expand);
    if ((uint64_t)ftello(out) != to.end || fflush(out) || fsync(fileno(out)) || fclose(out))
        fail("output was not written completely");
    incomplete = NULL;
    fclose(in);
    printf("%s %" PRIu64 " bytes into %" PRIu64 " bytes\n",
           expand ? "Expanded" : "Compacted", from.end, to.end);
    return EXIT_SUCCESS;
}
