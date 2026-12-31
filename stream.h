#ifndef A7_QWEN_STREAM_H
#define A7_QWEN_STREAM_H

#include "model.h"
#include "weights-check.h"

#include <pthread.h>

enum Policy {
    A7_LEGACY = -1, A7_MAP, A7_SYNC, A7_PREFETCH, A7_PREFIX,
    A7_BALANCED, A7_PACKED, A7_SHARED
};
enum Fill { FILL_EAGER, FILL_CHUNK, FILL_FIRST };
enum { A7_KV_PAGE = 4, A7_KV_BYTES = 2 * A7_LAYERS * A7_KV * sizeof(float) };
#define A7_DISK UINT32_MAX

typedef struct {
    uint64_t offset;            /* canonical model offset, never reordered */
    uint64_t fallback_offset;
    uint64_t file_offset;       /* physical offset in matrix_fd */
    unsigned bytes;
    unsigned fallback_stride;
    unsigned row;
    unsigned rows;
    unsigned check_first;
    uint32_t cache_at;          /* offset in cache, or A7_DISK */
} Tile;

typedef struct {
    unsigned first;
    unsigned end;
} Range;

typedef struct {
    void *data;
    int ready;
} Slot;

typedef struct {
    int fd;                     /* vectors and input embeddings */
    int matrix_fd;
    int fallback_fd;
    int compact;
    int fallback_compact;
    int async;
    unsigned tile_bytes;
    Tile *tiles;
    unsigned count;
    unsigned check_next;
    const WeightSum *checks;
    Slot slots[2];
    unsigned cache_count;
    uint8_t *cache;
    uint64_t cache_length;      /* high water mark including any padding */
    uint64_t cache_payload;
    uint64_t pool_bytes;
    uint64_t kv_bytes;
    unsigned *eviction_order;
    unsigned evicted;
    const uint8_t *mapping;
    size_t map_length;
    int first_fill;
    unsigned next_slot;
    unsigned end;
    pthread_t thread;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    int failed;
    int worker;
    uint64_t streamed_bytes;
    uint64_t mapped_bytes;
    uint64_t cached_bytes;
    uint64_t reread_bytes;
    uint64_t preload_bytes;
    unsigned retries;
    unsigned fallback_rows;
    unsigned advice_errors;
    void *recovered;
    double read_seconds;
    double wait_seconds;
    double check_seconds;
    double preload_seconds;
} Stream;

typedef struct {
    enum Policy policy;
    enum Fill fill;
    const char *layout;
    int create;
    int cold;
    uint64_t cache_limit;
    uint64_t pool_bytes;
} Plan;

double a7_time(void);
int a7_read(int fd, void *dst, size_t bytes, uint64_t offset);
int a7_discard(int fd, uint64_t offset, uint64_t bytes);
void a7_forget(int fd, uint64_t offset, uint64_t bytes);
int a7_read_checked(int fd, void *dst, unsigned bytes, uint64_t offset, WeightSum expected);
void a7_stream_init(Stream *s, int fd, int fallback_fd, int compact, int fallback_compact,
                    unsigned bytes, int async, const WeightSum *checks);
Range a7_stream_add(Stream *s, Tensor t, Tensor fallback);
int a7_stream_read_row(Stream *s, void *dst, Tensor t, Tensor fallback, unsigned row,
                       WeightSum expected);
void a7_stream_plan(Stream *s, const Plan *plan, unsigned classifier, uint64_t model_size,
                    uint64_t source_hash, WeightSum table_sum);
void a7_stream_reserve_kv(Stream *s, unsigned positions);
void a7_stream_start(Stream *s, unsigned end);
const void *a7_stream_take(Stream *s, unsigned index);
void a7_stream_release(Stream *s, unsigned index);
void a7_stream_finish(Stream *s);
void a7_stream_destroy(Stream *s);

static inline uint64_t a7_kv_capacity(unsigned positions)
{
    return (uint64_t)((positions + A7_KV_PAGE - 1) / A7_KV_PAGE) * A7_KV_PAGE * A7_KV_BYTES;
}

/* Pool pages grow backwards. Each layer's four K and four V rows stay adjacent. */
static inline float *a7_pool_row(const Stream *s, unsigned layer, unsigned position,
                                 unsigned value)
{
    uint8_t *page = s->cache + (size_t)(s->pool_bytes - a7_kv_capacity(position + 1));
    unsigned row = (2 * layer + value) * A7_KV_PAGE + position % A7_KV_PAGE;
    return (float *)page + row * A7_KV;
}

#endif
