#ifndef A7_QWEN_MODEL_H
#define A7_QWEN_MODEL_H

#include <stddef.h>
#include <stdint.h>

enum {
    A7_DIM = 896, A7_FFN = 4864, A7_LAYERS = 24, A7_VOCAB = 151936,
    A7_HEADS = 14, A7_KV_HEADS = 2, A7_HEAD = 64, A7_KV = A7_HEAD * A7_KV_HEADS,
    A7_EOS = 151643, A7_IM_END = 151645, A7_CONTEXT = 32768,
    A7_GROUP = 64, A7_PAGE = 4096,
};

enum A7Field {
    INPUT_NORM, POST_NORM, Q_BIAS, K_BIAS, V_BIAS, VECTOR_COUNT,
    Q_WEIGHT = VECTOR_COUNT, K_WEIGHT, V_WEIGHT, O_WEIGHT,
    GATE_WEIGHT, UP_WEIGHT, DOWN_WEIGHT, FIELD_COUNT,
};

typedef struct {
    float scale;
    int16_t sum;
    uint16_t reserved;
    uint8_t weights[A7_GROUP / 2];
} Q4Block;

typedef struct {
    uint16_t maximum;
    int16_t sum;
    uint8_t weights[A7_GROUP / 2];
} CompactBlock;

typedef struct {
    uint64_t offset;
    uint32_t rows;
    uint32_t cols;
} Tensor;

typedef struct {
    Tensor final_norm;
    Tensor layer[A7_LAYERS][FIELD_COUNT];
    Tensor embedding;
    uint64_t matrix_begin;
    uint64_t end;
} Layout;

typedef struct {
    char magic[8];
    uint64_t length;
    uint64_t source_length;
    uint64_t source_header_hash;
} ModelHeader;

#define A7_MAGIC "A7QW4\x01\0"
#define A7_COMPACT_MAGIC "A7QW4\x02\0"
_Static_assert(sizeof(Q4Block) == 40, "Q4 file layout");
_Static_assert(sizeof(CompactBlock) == 36, "compact Q4 file layout");
_Static_assert(sizeof(ModelHeader) == 32, "model header layout");
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian file format");

static inline uint64_t a7_align(uint64_t value)
{
    return (value + A7_PAGE - 1) & ~(uint64_t)(A7_PAGE - 1);
}

static inline uint64_t a7_row_bytes(unsigned cols)
{
    return (uint64_t)(cols / A7_GROUP) * sizeof(Q4Block);
}

static inline unsigned a7_stored_row_bytes(unsigned cols, int compact)
{
    unsigned block_bytes = compact ? sizeof(CompactBlock) : sizeof(Q4Block);
    return (cols / A7_GROUP) * block_bytes;
}

static inline Tensor a7_add(uint64_t *end, unsigned rows, unsigned cols, int compact)
{
    if (rows)
        *end = a7_align(*end);
    Tensor t = {*end, rows, cols};
    *end += rows ? (uint64_t)rows * a7_stored_row_bytes(cols, compact) : cols * sizeof(uint16_t);
    return t;
}

static inline Layout a7_stored_layout(int compact)
{
    Layout model;
    uint64_t next = A7_PAGE;
    model.final_norm = a7_add(&next, 0, A7_DIM, compact);
    for (int i = 0; i < A7_LAYERS; ++i) {
        Tensor *t = model.layer[i];
        t[INPUT_NORM] = a7_add(&next, 0, A7_DIM, compact);
        t[POST_NORM] = a7_add(&next, 0, A7_DIM, compact);
        t[Q_BIAS] = a7_add(&next, 0, A7_DIM, compact);
        t[K_BIAS] = a7_add(&next, 0, A7_KV, compact);
        t[V_BIAS] = a7_add(&next, 0, A7_KV, compact);
    }
    model.matrix_begin = a7_align(next);
    for (int i = 0; i < A7_LAYERS; ++i) {
        Tensor *t = model.layer[i];
        t[Q_WEIGHT] = a7_add(&next, A7_DIM, A7_DIM, compact);
        t[K_WEIGHT] = a7_add(&next, A7_KV, A7_DIM, compact);
        t[V_WEIGHT] = a7_add(&next, A7_KV, A7_DIM, compact);
        t[O_WEIGHT] = a7_add(&next, A7_DIM, A7_DIM, compact);
        t[GATE_WEIGHT] = a7_add(&next, A7_FFN, A7_DIM, compact);
        t[UP_WEIGHT] = a7_add(&next, A7_FFN, A7_DIM, compact);
        t[DOWN_WEIGHT] = a7_add(&next, A7_DIM, A7_FFN, compact);
    }
    model.embedding = a7_add(&next, A7_VOCAB, A7_DIM, compact);
    model.end = next;
    return model;
}

static inline Layout a7_layout(void)
{
    return a7_stored_layout(0);
}

static inline float a7_bf16(uint16_t raw)
{
    union { uint32_t bits; float value; } word = {.bits = (uint32_t)raw << 16};
    return word.value;
}

#endif
