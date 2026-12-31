#define _DEFAULT_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "compact.h"
#include "stream.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/mman.h>
#include <unistd.h>

static void fail(const char *reason)
{
    fprintf(stderr, "stream: %s\n", reason);
    exit(EXIT_FAILURE);
}

double a7_time(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        fail("cannot read monotonic clock");
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int a7_read(int fd, void *dst, size_t bytes, uint64_t offset)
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

void a7_stream_init(Stream *s, int fd, int fallback_fd, int compact, int fallback_compact,
                    unsigned bytes, int async,
                    const WeightSum *checks)
{
    *s = (Stream){
        .fd = fd, .matrix_fd = fd, .fallback_fd = fallback_fd, .tile_bytes = bytes, .async = async,
        .compact = compact, .fallback_compact = fallback_compact,
        .check_next = A7_VECTORS, .checks = checks,
    };
    if (pthread_mutex_init(&s->mutex, NULL) || pthread_cond_init(&s->changed, NULL))
        fail("cannot initialize read synchronization");
}

Range a7_stream_add(Stream *s, Tensor t, Tensor fallback)
{
    unsigned stride = a7_stored_row_bytes(t.cols, s->compact);
    unsigned fallback_stride = a7_stored_row_bytes(t.cols, s->fallback_compact);
    unsigned rows_per_tile = s->tile_bytes / stride;
    if (!rows_per_tile)
        fail("a tile must fit at least one row");
    unsigned count = (t.rows + rows_per_tile - 1) / rows_per_tile;
    Range range = {s->count, s->count + count};
    Tile *tiles = realloc(s->tiles, range.end * sizeof(*tiles));
    if (!tiles)
        fail("cannot allocate tile index");
    s->tiles = tiles;
    for (unsigned row = 0; row < t.rows; row += rows_per_tile) {
        unsigned rows = t.rows - row < rows_per_tile ? t.rows - row : rows_per_tile;
        s->tiles[s->count++] = (Tile){
            .offset = t.offset + (uint64_t)row * stride,
            .file_offset = t.offset + (uint64_t)row * stride, .cache_at = A7_DISK,
            .fallback_offset = fallback.offset + (uint64_t)row * fallback_stride,
            .bytes = rows * stride, .fallback_stride = fallback_stride,
            .row = row, .rows = rows, .check_first = s->check_next + row,
        };
    }
    s->check_next += t.rows;
    return range;
}

int a7_discard(int fd, uint64_t offset, uint64_t bytes)
{
#ifdef POSIX_FADV_DONTNEED
    return posix_fadvise(fd, (off_t)offset, (off_t)bytes, POSIX_FADV_DONTNEED);
#else
    (void)fd;
    (void)offset;
    (void)bytes;
    return ENOTSUP;
#endif
}

void a7_forget(int fd, uint64_t offset, uint64_t bytes)
{
    const uint64_t page = offset & ~(uint64_t)(A7_PAGE - 1);
    (void)a7_discard(fd, page, a7_align(offset + bytes) - page);
}

int a7_read_checked(int fd, void *dst, unsigned bytes, uint64_t offset, WeightSum expected)
{
    for (int attempt = 0; attempt < A7_READ_ATTEMPTS; ++attempt) {
        if (!a7_read(fd, dst, bytes, offset) &&
            a7_same_sum(a7_weight_sum(dst, bytes), expected))
            return 0;
        a7_forget(fd, offset, bytes);
    }
    return -1;
}

/* The producer and consumer independently walk the same immutable plan.
   Slot parity follows cache misses, not the tensor or tile number. */
static int needs_read(const Stream *s, const Tile *t)
{
    return s->first_fill || t->cache_at == A7_DISK;
}

static void *destination(const Stream *s, const Tile *t, const Slot *slot)
{
    return t->cache_at == A7_DISK ? slot->data : s->cache + t->cache_at;
}

static int read_tile(Stream *s, unsigned index, void *data)
{
    const Tile *tile = &s->tiles[index];
    double start = a7_time();
    if (a7_read(s->matrix_fd, data, tile->bytes, tile->file_offset))
        return -1;
    if (a7_discard(s->matrix_fd, tile->file_offset, tile->bytes))
        ++s->advice_errors;
    s->read_seconds += a7_time() - start;
    s->streamed_bytes += tile->bytes;
    return 0;
}

static void *prefetch(void *arg)
{
    Stream *s = arg;
    unsigned misses = 0;
    for (unsigned i = 0; i < s->end; ++i) {
        const Tile *t = &s->tiles[i];
        if (!needs_read(s, t))
            continue;
        Slot *slot = &s->slots[misses++ & 1u];
        pthread_mutex_lock(&s->mutex);
        while (slot->ready)
            pthread_cond_wait(&s->changed, &s->mutex);
        pthread_mutex_unlock(&s->mutex);

        int result = read_tile(s, i, destination(s, t, slot));
        pthread_mutex_lock(&s->mutex);
        s->failed = result;
        slot->ready = result == 0;
        pthread_cond_broadcast(&s->changed);
        pthread_mutex_unlock(&s->mutex);
        if (result)
            break;
    }
    return NULL;
}

void a7_stream_start(Stream *s, unsigned end)
{
    s->end = end;
    s->next_slot = 0;
    s->check_seconds = 0.0;
    s->cached_bytes = 0;
    s->mapped_bytes = 0;
    s->read_seconds = 0.0;
    s->wait_seconds = 0.0;
    s->streamed_bytes = 0;
    s->reread_bytes = 0;
    s->retries = 0;
    s->fallback_rows = 0;
    if (s->async && (s->first_fill || end > s->cache_count)) {
        if (pthread_create(&s->thread, NULL, prefetch, s))
            fail("cannot start the prefetch thread");
        s->worker = 1;
    }
}

static int read_weight_row(Stream *s, void *row, unsigned stride, uint64_t offset,
                           unsigned fallback_stride, uint64_t fallback_offset,
                           WeightSum expected, int fallback, int primary_fd)
{
    if (!fallback || s->compact == s->fallback_compact) {
        int fd = fallback ? s->fallback_fd : primary_fd;
        uint64_t pos = fallback ? fallback_offset : offset;
        return a7_read(fd, row, stride, pos) || !a7_same_sum(a7_weight_sum(row, stride), expected);
    }

    union {
        Q4Block wide[A7_FFN / A7_GROUP];
        CompactBlock narrow[A7_FFN / A7_GROUP];
    } source;
    if (a7_read(s->fallback_fd, &source, fallback_stride, fallback_offset))
        return -1;
    if (s->compact) {
        CompactBlock *out = row;
        for (unsigned i = 0; i < stride / sizeof(*out); ++i)
            if (a7_pack_lossless(&out[i], &source.wide[i]))
                return -1;
    } else {
        Q4Block *out = row;
        for (unsigned i = 0; i < stride / sizeof(*out); ++i)
            if (a7_expand_lossless(&out[i], &source.narrow[i]))
                return -1;
    }
    return !a7_same_sum(a7_weight_sum(row, stride), expected);
}

int a7_stream_read_row(Stream *s, void *dst, Tensor t, Tensor fallback, unsigned row,
                       WeightSum expected)
{
    unsigned stride = a7_stored_row_bytes(t.cols, s->compact);
    unsigned fallback_stride = a7_stored_row_bytes(t.cols, s->fallback_compact);
    uint64_t offset = t.offset + (uint64_t)row * stride;
    uint64_t fallback_offset = fallback.offset + (uint64_t)row * fallback_stride;
    if (!a7_read_checked(s->fd, dst, stride, offset, expected))
        return 0;
    for (int attempt = 0; s->fallback_fd >= 0 && attempt < A7_READ_ATTEMPTS; ++attempt) {
        if (!read_weight_row(s, dst, stride, offset, fallback_stride, fallback_offset, expected, 1, s->fd))
            return 0;
        a7_forget(s->fallback_fd, fallback_offset, fallback_stride);
    }
    return -1;
}

static void recover_row(Stream *s, void *row, const Tile *tile, unsigned index,
                        WeightSum expected)
{
    unsigned stride = tile->bytes / tile->rows;
    unsigned fallback_stride = tile->fallback_stride;
    uint64_t offset = tile->file_offset + (uint64_t)index * stride;
    uint64_t fallback_offset = tile->fallback_offset + (uint64_t)index * fallback_stride;
    fprintf(stderr, "retry_row canonical=%" PRIu64 " physical=%" PRIu64
            " row=%u from=%s slot=%d\n",
            tile->offset + (uint64_t)index * stride, offset, tile->row + index,
            tile->cache_at != A7_DISK ? "cache" : s->mapping ? "mmap" : "read",
            !s->async || !needs_read(s, tile) ? -1 : (int)(s->next_slot & 1u));
    for (unsigned i = 0; i < A7_READ_ATTEMPTS; ++i) {
        int fallback = s->fallback_fd >= 0 && (i & 1u);
        if (fallback)
            a7_forget(s->fallback_fd, fallback_offset, fallback_stride);
        else
            a7_forget(s->matrix_fd, offset, stride);
        ++s->retries;
        s->reread_bytes += fallback ? fallback_stride : stride;
        if (!read_weight_row(s, row, stride, offset, fallback_stride, fallback_offset, expected, fallback, s->matrix_fd)) {
            s->fallback_rows += fallback;
            return;
        }
    }
    fprintf(stderr, "unverified weight row at offset %" PRIu64 "\n", offset);
    fail("weight row still disagrees with its checksum after rereading");
}

static const void *recover(Stream *s, const Tile *tile, const WeightSum *expected,
                           const void *data)
{
    const unsigned stride = tile->bytes / tile->rows;
    fprintf(stderr, "retrying weight tile at offset %" PRIu64 "\n", tile->offset);
    s->recovered = malloc(tile->bytes);
    if (!s->recovered)
        fail("cannot allocate an alternate read buffer");
    uint8_t *row = (uint8_t *)s->recovered;
    memcpy(row, data, tile->bytes);
    /* Drop the faulty mapping before asking the kernel to re-read a row. */
    if (s->mapping) {
        long ps = sysconf(_SC_PAGESIZE);
        if (ps > 0) {
            size_t base = tile->offset / ps * ps;
            (void)madvise((void *)(s->mapping + base),
                          tile->offset + tile->bytes - base, MADV_DONTNEED);
        }
    }
    for (unsigned i = 0; i < tile->rows; ++i, row += stride)
        if (!a7_same_sum(a7_weight_sum(row, stride), expected[i]))
            recover_row(s, row, tile, i, expected[i]);
    return s->recovered;
}

const void *a7_stream_take(Stream *s, unsigned index)
{
    const Tile *tile = &s->tiles[index];
    double start = a7_time();
    const void *data;
    if (s->mapping) {
        data = s->mapping + tile->offset;
        s->mapped_bytes += tile->bytes;
    } else if (!needs_read(s, tile)) {
        data = s->cache + tile->cache_at;
        s->cached_bytes += tile->bytes;
    } else if (s->async) {
        Slot *slot = &s->slots[s->next_slot & 1u];
        pthread_mutex_lock(&s->mutex);
        while (!slot->ready && !s->failed)
            pthread_cond_wait(&s->changed, &s->mutex);
        if (s->failed)
            fail("prefetch could not read a full weight tile");
        data = destination(s, tile, slot);
        pthread_mutex_unlock(&s->mutex);
    } else {
        void *dst = destination(s, tile, &s->slots[0]);
        if (read_tile(s, index, dst))
            fail("cannot read a full weight tile");
        data = dst;
    }
    double checked = a7_time();
    s->wait_seconds += checked - start;
    const WeightSum *expected = s->checks + tile->check_first;
    int ok = a7_check_rows(data, expected, tile->bytes / tile->rows, tile->rows);
    s->check_seconds += a7_time() - checked;
    if (!ok) {
        start = a7_time();
        data = recover(s, tile, expected, data);
        s->wait_seconds += a7_time() - start;
    }
    return data;
}

void a7_stream_release(Stream *s, unsigned index)
{
    const Tile *tile = &s->tiles[index];
    if (s->recovered) {
        if (tile->cache_at != A7_DISK)
            memcpy(s->cache + tile->cache_at, s->recovered, tile->bytes);
        free(s->recovered);
        s->recovered = NULL;
    }
    if (!s->async || !needs_read(s, tile))
        return;
    Slot *slot = &s->slots[s->next_slot++ & 1u];
    pthread_mutex_lock(&s->mutex);
    slot->ready = 0;
    pthread_cond_broadcast(&s->changed);
    pthread_mutex_unlock(&s->mutex);
}

void a7_stream_finish(Stream *s)
{
    if (s->worker) {
        if (pthread_join(s->thread, NULL))
            fail("cannot join the prefetch thread");
        s->worker = 0;
    }
    s->first_fill = 0;
}

void a7_stream_destroy(Stream *s)
{
    pthread_cond_destroy(&s->changed);
    pthread_mutex_destroy(&s->mutex);
    if (s->mapping)
        munmap((void *)s->mapping, s->map_length);
    if (s->matrix_fd != s->fd)
        close(s->matrix_fd);
    free(s->eviction_order);
    free(s->cache);
    free(s->tiles);
    free(s->slots[0].data);
    free(s->slots[1].data);
}
