#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "model.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { PACK_ROWS = 256, BF16_INFINITY = 0x7f80 };

typedef struct {
    float scale;
    uint16_t cuts[7];
} Quantizer;

static Quantizer quantizer[BF16_INFINITY];
static uint16_t input[PACK_ROWS * A7_FFN];
static Q4Block output[PACK_ROWS * (A7_FFN / A7_GROUP)];
static const char *partial_path;

static void fail(const char *reason)
{
    fprintf(stderr, "pack: %s\n", reason);
    exit(EXIT_FAILURE);
}

static void remove_partial(void)
{
    if (partial_path)
        unlink(partial_path);
}

static int read_all(int fd, void *dst, size_t bytes, uint64_t offset)
{
    char *p = dst;
    while (bytes) {
        ssize_t n = pread(fd, p, bytes, (off_t)offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return -1;
        p += n;
        bytes -= (size_t)n;
        offset += (uint64_t)n;
    }
    return 0;
}

static void write_all(int fd, const void *src, size_t bytes)
{
    const char *p = src;
    while (bytes) {
        ssize_t n = write(fd, p, bytes);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            fail("failed writing packed weights");
        p += n;
        bytes -= (size_t)n;
    }
}

static void prepare_quantizers(void)
{
    for (unsigned bits = 1; bits < BF16_INFINITY; ++bits) {
        Quantizer *q = &quantizer[bits];
        q->scale = a7_bf16((uint16_t)bits) / 7.0f;
        for (unsigned i = 0; i < 7; ++i) {
            union { float value; uint32_t bits; } cut = {.value = (i + 0.5f) * q->scale};
            q->cuts[i] = (uint16_t)((cut.bits + 0xffffu) >> 16);
        }
    }
}

static inline int quantize(uint16_t bits, const uint16_t *cut)
{
    const unsigned mag = bits & 0x7fffu;
    int q;
    if (mag < cut[3])
        q = mag < cut[1] ? (mag >= cut[0]) : 2 + (mag >= cut[2]);
    else
        q = mag < cut[5] ? 4 + (mag >= cut[4]) : 6 + (mag >= cut[6]);
    return bits & 0x8000u ? -q : q;
}

static void pack_block(Q4Block *dst, const uint16_t *src)
{
    unsigned max = 0;
    for (unsigned i = 0; i < A7_GROUP; ++i) {
        unsigned mag = src[i] & 0x7fffu;
        if (mag > max)
            max = mag;
    }
    if (max >= BF16_INFINITY)
        fail("non-finite BF16 matrix element");
    const Quantizer *q = &quantizer[max];
    dst->scale = q->scale;
    dst->reserved = 0;
    int sum = 0;
    for (unsigned i = 0; i < A7_GROUP / 2; ++i) {
        int a = max ? quantize(src[2 * i], q->cuts) : 0;
        int b = max ? quantize(src[2 * i + 1], q->cuts) : 0;
        sum += a + b;
        dst->weights[i] = (uint8_t)((a + 8) | ((b + 8) << 4));
    }
    dst->sum = (int16_t)sum;
}

static void pack_tensor(FILE *plan, int source, int packed, uint64_t source_size,
                        uint64_t header_len, Tensor t)
{
    uint64_t offset, bytes;
    const unsigned rows = t.rows ? t.rows : 1;
    if (fscanf(plan, "%" SCNu64 " %" SCNu64, &offset, &bytes) != 2 ||
        bytes != 2ull * rows * t.cols || offset < header_len || offset > source_size ||
        bytes > source_size - offset)
        fail("pack plan has an invalid tensor range");
    off_t position = lseek(packed, 0, SEEK_CUR);
    if (position < 0 || (uint64_t)position > t.offset || t.offset - (uint64_t)position >= A7_PAGE)
        fail("packed output is outside the expected tensor layout");
    static const uint8_t padding[A7_PAGE];
    write_all(packed, padding, (size_t)(t.offset - (uint64_t)position));
    for (unsigned start = 0; start < rows; start += PACK_ROWS) {
        const unsigned batch = rows - start < PACK_ROWS ? rows - start : PACK_ROWS;
        const size_t elements = (size_t)batch * t.cols;
        const size_t read_bytes = elements * sizeof(uint16_t);
        if (read_all(source, input, read_bytes, offset) < 0)
            fail("failed reading original weights");
        offset += read_bytes;
        if (!t.rows) {
            for (size_t j = 0; j < elements; ++j)
                if ((input[j] & 0x7fffu) >= BF16_INFINITY)
                    fail("non-finite BF16 normalization or bias");
            write_all(packed, input, read_bytes);
        } else {
            for (size_t j = 0; j < elements / A7_GROUP; ++j)
                pack_block(&output[j], &input[j * A7_GROUP]);
            write_all(packed, output, elements / A7_GROUP * sizeof(Q4Block));
        }
        if (rows == A7_VOCAB && ((start + batch) % 16384 == 0 || start + batch == rows))
            fprintf(stderr, "packed embedding %u/%u rows\n", start + batch, rows);
    }
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: %s PLAN MODEL.safetensors OUTPUT.a7q4\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE *plan = fopen(argv[1], "r");
    int source = open(argv[2], O_RDONLY);
    if (!plan || source < 0)
        fail("cannot open pack plan or source");
    Layout layout = a7_layout();
    ModelHeader header = {.magic = A7_MAGIC, .length = layout.end};
    char magic[8];
    uint64_t header_len;
    if (fscanf(plan, "%7s %" SCNu64 " %" SCNu64 " %" SCNu64, magic,
               &header.source_length, &header_len, &header.source_header_hash) != 4 ||
        strcmp(magic, "A7PLAN1") || header_len < 10 || header_len > 1048584)
        fail("invalid pack plan header");

    struct stat info;
    if (fstat(source, &info) || (uint64_t)info.st_size != header.source_length)
        fail("source model size differs from the pack plan");
    if (read_all(source, input, (size_t)header_len, 0) < 0)
        fail("cannot read source model header");
    uint64_t hash = UINT64_C(14695981039346656037);
    const uint8_t *raw_header = (const uint8_t *)input;
    for (size_t i = 0; i < header_len; ++i)
        hash = (hash ^ raw_header[i]) * UINT64_C(1099511628211);
    if (hash != header.source_header_hash)
        fail("source model header differs from the pack plan");

    int packed = open(argv[3], O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (packed < 0) {
        perror(argv[3]);
        return EXIT_FAILURE;
    }
    partial_path = argv[3];
    atexit(remove_partial);
    write_all(packed, &header, sizeof(header));
    prepare_quantizers();
    pack_tensor(plan, source, packed, header.source_length, header_len, layout.final_norm);
    for (int layer = 0; layer < A7_LAYERS; ++layer)
        for (int field = 0; field < VECTOR_COUNT; ++field)
            pack_tensor(plan, source, packed, header.source_length, header_len, layout.layer[layer][field]);
    for (int layer = 0; layer < A7_LAYERS; ++layer) {
        for (int field = Q_WEIGHT; field < FIELD_COUNT; ++field)
            pack_tensor(plan, source, packed, header.source_length, header_len, layout.layer[layer][field]);
        fprintf(stderr, "packed layer %d/%d\n", layer + 1, A7_LAYERS);
    }
    pack_tensor(plan, source, packed, header.source_length, header_len, layout.embedding);
    char unexpected;
    if (fscanf(plan, " %c", &unexpected) == 1 || ferror(plan))
        fail("unexpected data after last pack-plan entry");
    if (fsync(packed) || close(packed))
        fail("cannot flush packed file");
    partial_path = NULL;
    fclose(plan);
    close(source);
    fprintf(stderr, "packed %" PRIu64 " bytes\n", header.length);
    return EXIT_SUCCESS;
}
