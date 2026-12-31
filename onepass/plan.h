/* One request, a single sweep of all transformer weights during prefill.
 * The last matrix (the output head) is visited after the prompt workspace dies. */
#ifndef A7_SINGLE_PASS_PLAN_H
#define A7_SINGLE_PASS_PLAN_H
#include "kernel.h"
#include "stream.h"
#include <stdlib.h>

typedef Activation PackedInput[A7_FFN / A7_GROUP];
enum {
    MAX_POSITIONS = 1024, TILE_SIZE = 512u << 10, MAX_TILES = 672,
    RESIDENT = 64u << 20, FIXED = 8u << 20, ARENA = 72u << 20,
    ROW = A7_DIM / A7_GROUP * sizeof(CompactBlock),
    HEAD_TILE = TILE_SIZE / ROW * ROW,
    MATRIX_BYTES = (A7_LAYERS*(2*A7_DIM + 2*A7_KV + 3*A7_FFN) + A7_VOCAB)*ROW,
    KV_ROW = 2 * A7_KV * sizeof(float),
    WORK_ROW = (A7_DIM + 2 * A7_KV + A7_HEAD + 1 + A7_FFN) * sizeof(float) + sizeof(PackedInput)
};
_Static_assert(ROW == 504 && KV_ROW == 1024 && WORK_ROW == 34964, "check model layout");
_Static_assert(4*A7_DIM <= A7_FFN, "attention scratch must fit inside gate");
_Static_assert(_Alignof(Activation) <= 4 && _Alignof(CompactBlock) <= 4, "alignment");

typedef struct {
    unsigned body, head, slab, bytes;
} Arena;

static inline Arena placement(unsigned prompt)
{
    if (!prompt || prompt > MAX_POSITIONS) return (Arena){0};
    unsigned work = prompt * WORK_ROW;
    unsigned loan = work > ARENA-RESIDENT ? work-(ARENA-RESIDENT) : 0;
    unsigned head = (loan+HEAD_TILE-1)/HEAD_TILE * HEAD_TILE;
    unsigned body = RESIDENT-head;
    unsigned high = body+work > RESIDENT+WORK_ROW ? body+work : RESIDENT+WORK_ROW;
    if (high > ARENA || head > A7_VOCAB*ROW) return (Arena){0};
    return (Arena){body, head, body / A7_LAYERS / 4 * 4, high};
}

static inline unsigned layer_hot(Arena a, unsigned positions)
{
    return (a.slab - positions*KV_ROW)/ROW * ROW;
}

static inline float *history(uint8_t *base, Arena a, unsigned layer, unsigned pos, unsigned value)
{
    return (float *)(base + (layer+1)*a.slab - (pos+1)*KV_ROW) + value*A7_KV;
}

typedef struct {
    float (*x)[A7_DIM], (*k)[A7_KV], (*v)[A7_KV], *scales;
    float (*cos)[A7_HEAD/2], (*sin)[A7_HEAD/2];
    PackedInput *quant;
    float (*gate)[A7_FFN];
    float (*norm)[A7_DIM], (*q)[A7_DIM], (*att)[A7_DIM], (*projected)[A7_DIM];
    unsigned width;
} Batch;

/* Set views only. No writes to the workspace until its previous owner has retired. */
static inline void view(Batch *b, unsigned width, uint8_t *base)
{
    b->width = width;
    uint8_t *p = base;
#define SLICE(name) do { b->name = (void *)p; p += width * sizeof(*b->name); } while (0)
    SLICE(x); SLICE(k); SLICE(v); SLICE(scales); SLICE(cos); SLICE(sin); SLICE(quant);
    uint8_t *temp = p;
    SLICE(gate);
    if (p != base + width*WORK_ROW) abort();
    p = temp;
    SLICE(norm); SLICE(q); SLICE(att); SLICE(projected);
    if (p > base + width*WORK_ROW) abort();
#undef SLICE
}

/* Across the change of layout only the last hidden state, not the prompt,
 * is needed by the head. All persistent KV lives in separate layer slabs. */
static inline void to_decode(Batch *b, uint8_t *base)
{
    const float *last = b->x[b->width-1];
    view(b, 1, base+RESIDENT);
    memmove(b->x[0], last, sizeof(*b->x));
}

typedef struct {
    Range matrix[A7_LAYERS][FIELD_COUNT], head;
} Walk;

/* Rebuild immutable descriptors only with the reader stopped. Each layer
 * retains a prefix in its native row order. No split rows or cache moves. */
int build_walk(Stream *s, Walk *w, Arena a, const Layout *model, const Layout *spare,
               unsigned previous, unsigned prompt);

#endif
