#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "stream.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* A small, non-uniform synthetic matrix stream. No model, network, or board.
   Include short final tiles and arbitrary gaps between resident regions. */
enum { ROWS = 1081, STRIDE = 36, PAGE = A7_KV_PAGE * A7_KV_BYTES };
static WeightSum sums[A7_VECTORS + (A7_LAYERS + 1) * ROWS];
static Tensor tensors[A7_LAYERS + 1];
static uint64_t size;
static const uint64_t hash = 527;

static void fixture(int fd)
{
    unsigned check = A7_VECTORS;
    size = A7_PAGE;
    for (unsigned layer = 0; layer <= A7_LAYERS; ++layer) {
        Tensor t = a7_add(&size, ROWS, A7_GROUP, 1);
        tensors[layer] = t;
        for (unsigned i = 0; i < ROWS; ++i) {
            uint32_t row[STRIDE / 4] = {layer + 1, i, check};
            sums[check++] = a7_weight_sum(row, sizeof(row));
            assert(pwrite(fd, row, sizeof(row), t.offset + i * STRIDE) == sizeof(row));
        }
    }
}

static void setup(Stream *s, int fd, Plan plan, unsigned tile)
{
    a7_stream_init(s, fd, -1, 1, 1, tile, plan.policy >= A7_PREFETCH, sums);
    for (int i = 0; i <= A7_LAYERS; ++i)
        a7_stream_add(s, tensors[i], tensors[i]);
    unsigned classifier = s->count / (A7_LAYERS + 1) * A7_LAYERS;
    a7_stream_plan(s, &plan, classifier, size, hash, (WeightSum){13, 97});
}

static void walk(Stream *s, unsigned end)
{
    a7_stream_start(s, end);
    for (unsigned i = 0; i < end; ++i) {
        const Tile *t = &s->tiles[i];
        const uint32_t *p = a7_stream_take(s, i);
        for (unsigned j = 0; j < t->rows; ++j, p += STRIDE / 4) {
            assert(p[0] == i / (s->count / (A7_LAYERS + 1)) + 1);
            assert(p[1] == t->row + j);
            assert(p[2] == t->check_first + j);
        }
        a7_stream_release(s, i);
    }
    a7_stream_finish(s);
    unsigned matrices = end / (s->count / (A7_LAYERS + 1));
    assert(s->streamed_bytes + s->cached_bytes + s->mapped_bytes == matrices * ROWS * STRIDE);
}

static void test_shared(Stream *s)
{
    unsigned initial = s->cache_count;
    for (unsigned page = 0; page < 4; ++page) {
        a7_stream_reserve_kv(s, (page + 1) * A7_KV_PAGE);
        assert(s->cache_length + s->kv_bytes <= s->pool_bytes);
        for (unsigned j = page * A7_KV_PAGE; j < (page + 1) * A7_KV_PAGE; ++j)
            for (unsigned l = 0; l < A7_LAYERS; ++l)
                for (unsigned v = 0; v < 2; ++v) {
                    float *p = a7_pool_row(s, l, j, v);
                    for (unsigned k = 0; k < A7_KV; ++k)
                        p[k] = (float)(10000 * j + 300 * l + A7_KV * v + k);
                }
        walk(s, s->count);
        for (unsigned j = 0; j < (page + 1) * A7_KV_PAGE; ++j)
            for (unsigned l = 0; l < A7_LAYERS; ++l)
                for (unsigned v = 0; v < 2; ++v) {
                    float *p = a7_pool_row(s, l, j, v);
                    for (unsigned k = 0; k < A7_KV; ++k)
                        assert(p[k] == (float)(10000 * j + 300 * l + A7_KV * v + k));
                }
        assert(!s->retries);
    }
    assert(s->cache_count == 0 && initial && s->evicted == initial);
}

/* Corrupt both a resident candidate and the streamed classifier. The
   original and packed file offsets differ. Every recovery must address
   the canonical backup, and a repaired resident tile must stay repaired. */
static void test_recovery(int fd, int backup)
{
    for (int policy = A7_MAP; policy <= A7_SHARED; ++policy) {
        char side[] = "fault-XXXXXX";
        Plan plan = {.policy = (enum Policy)policy, .layout = side};
        if (policy >= A7_PREFIX)
            plan.cache_limit = 3 * PAGE;
        if (policy == A7_SHARED)
            plan.pool_bytes = 4 * PAGE;
        Stream s;
        if (policy == A7_PACKED) {
            int path = mkstemp(side);
            assert(path >= 0);
            close(path);
            assert(unlink(side) == 0);
            plan.create = 1;
            setup(&s, fd, plan, 8192);
            a7_stream_destroy(&s);
            plan.create = 0;
        }
        setup(&s, fd, plan, 8192);
        int target = policy == A7_PACKED ? open(side, O_RDWR) : fd;
        assert(target >= 0);
        const off_t offsets[] = {(off_t)s.tiles[0].file_offset,
                                 (off_t)s.tiles[s.count-1].file_offset};
        if (policy >= A7_PREFIX)
            assert(s.tiles[0].cache_at != A7_DISK);
        a7_stream_destroy(&s);
        uint32_t saved[2], bad = UINT32_MAX;
        for (int i = 0; i < 2; ++i) {
            assert(pread(target, &saved[i], sizeof(bad), offsets[i]) == sizeof(bad));
            assert(pwrite(target, &bad, sizeof(bad), offsets[i]) == sizeof(bad));
        }
        setup(&s, fd, plan, 8192);
        s.fallback_fd = backup;
        walk(&s, s.count);
        assert(s.fallback_rows == 2 && s.retries == 4);
        walk(&s, s.count);
        assert(s.fallback_rows == (policy >= A7_PREFIX ? 1u : 2u));
        a7_stream_destroy(&s);
        for (int i = 0; i < 2; ++i)
            assert(pwrite(target, &saved[i], sizeof(bad), offsets[i]) == sizeof(bad));
        if (policy == A7_PACKED) {
            close(target);
            assert(unlink(side) == 0);
        }
    }
}

int main(void)
{
    FILE *file = tmpfile();
    assert(file);
    int fd = fileno(file);
    fixture(fd);
    for (unsigned tile = 8192; tile <= 32768; tile *= 2) {
        uint64_t baseline = 0;
        char side[] = "test-XXXXXX";
        int tmp = mkstemp(side);
        assert(tmp >= 0);
        close(tmp);
        assert(unlink(side) == 0);
        for (int policy = A7_MAP; policy <= A7_SHARED; ++policy) {
            Plan p = {.policy = (enum Policy)policy, .layout = side};
            if (policy >= A7_PREFIX)
                p.cache_limit = 3 * PAGE;
            if (policy == A7_SHARED)
                p.pool_bytes = 4 * PAGE;
            Stream s;
            if (policy == A7_PACKED) {
                p.create = 1;
                setup(&s, fd, p, tile);
                a7_stream_destroy(&s);
                p.create = 0;
            }
            for (unsigned fill = 0; fill <= (policy >= A7_PREFIX ? FILL_FIRST : 0); ++fill) {
                if (fill == FILL_CHUNK && (policy == A7_SHARED || policy == A7_BALANCED))
                    continue;
                p.fill = (enum Fill)fill;
                setup(&s, fd, p, tile);
                if (policy == A7_PREFIX)
                    baseline = s.cache_payload;
                if (policy >= A7_BALANCED)
                    assert(s.cache_payload == baseline);
                walk(&s, s.count - s.count / (A7_LAYERS + 1));
                walk(&s, s.count);
                assert(!s.retries && s.cached_bytes == s.cache_payload);
                if (policy == A7_SHARED)
                    test_shared(&s);
                a7_stream_destroy(&s);
            }
        }
        assert(unlink(side) == 0);
    }
    FILE *backup = tmpfile();
    assert(backup);
    fixture(fileno(backup));
    fprintf(stderr, "fault injection: expected checksum failures follow\n");
    test_recovery(fd, fileno(backup));
    fclose(backup);
    fclose(file);
    puts("B0-B6 streaming, packing, partial passes, KV eviction and recovery passed");
    return 0;
}
