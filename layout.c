#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "stream.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void fail(const char *reason)
{
    fprintf(stderr, "layout: %s\n", reason);
    exit(EXIT_FAILURE);
}

static void *space(size_t n)
{
    void *p = malloc(n);
    if (!p)
        fail("allocation failed");
    return p;
}

/* Use the identical multiset of tile sizes as the prefix. Cut that ordered
   list into 24 equal-byte (up to rounding) segments. Shift each segment to
   the corresponding layer, wrapping the within-layer tile index if needed. */
static void place(Stream *s, const Plan *p, unsigned classifier)
{
    if (!p->cache_limit)
        return;
    const uint64_t base = s->tiles[0].offset;
    unsigned n = 0;
    uint64_t payload = 0;
    for (; n < classifier; ++n) {
        Tile *t = &s->tiles[n];
        if (t->offset + t->bytes - base > p->cache_limit)
            break;
        payload += t->bytes;
    }
    if (!n)
        return;
    s->cache_count = n;
    s->cache_payload = payload;
    if (p->policy < A7_BALANCED) {
        for (unsigned i = 0; i < n; ++i)
            s->tiles[i].cache_at = (uint32_t)(s->tiles[i].offset - base);
        s->cache_length = s->tiles[n - 1].offset + s->tiles[n - 1].bytes - base;
        return;
    }
    if (classifier % A7_LAYERS)
        fail("layers are not identical");
    unsigned width = classifier / A7_LAYERS;
    unsigned used = 0;
    uint64_t assigned = 0;
    for (unsigned l = 0; l < A7_LAYERS; ++l) {
        uint64_t target = payload * (l + 1) / A7_LAYERS;
        while (used < n && assigned + s->tiles[used].bytes / 2 <= target) {
            Tile *t = &s->tiles[l * width + used % width];
            if (t->cache_at != A7_DISK || t->bytes != s->tiles[used].bytes)
                fail("inconsistent per-layer tile geometry");
            t->cache_at = 0;
            assigned += t->bytes;
            ++used;
        }
    }
    if (assigned != payload || used != n)
        fail("incomplete placement");
    uint32_t off = 0;
    if (p->policy == A7_SHARED) {
        /* Stripe eviction priority across layers. The low addresses are
           retained longest. KV can take over the high addresses in place. */
        s->eviction_order = space(n * sizeof(unsigned));
        unsigned next[A7_LAYERS] = {0};
        for (unsigned k = 0; k < n;) {
            for (unsigned l = 0; l < A7_LAYERS; ++l) {
                while (next[l] < width && s->tiles[l * width + next[l]].cache_at == A7_DISK)
                    ++next[l];
                if (next[l] == width)
                    continue;
                unsigned i = l * width + next[l]++;
                s->eviction_order[k++] = i;
                s->tiles[i].cache_at = off;
                off += s->tiles[i].bytes;
            }
        }
    } else {
        for (unsigned i = 0; i < classifier; ++i) {
            Tile *t = &s->tiles[i];
            if (t->cache_at != A7_DISK) {
                t->cache_at = off;
                off += t->bytes;
            }
        }
    }
    s->cache_length = off;
}

void a7_stream_reserve_kv(Stream *s, unsigned positions)
{
    uint64_t need = a7_kv_capacity(positions);
    if (s->worker || need > s->pool_bytes || need < s->kv_bytes)
        fail("invalid KV reservation");
    while (s->cache_length + need > s->pool_bytes) {
        unsigned index = s->eviction_order[--s->cache_count];
        Tile *t = &s->tiles[index];
        s->cache_length = t->cache_at;
        s->cache_payload -= t->bytes;
        t->cache_at = A7_DISK;
        ++s->evicted;
    }
    s->kv_bytes = need;
}

/* B5 is a sidecar. The original vectors, embedding lookup and checksum
   index stay in the canonical layout. Each matrix row is copied exactly
   once. A versioned header binds the external file to the placement. */
typedef struct {
    char magic[8];
    uint64_t source_hash, length, resident, cache_limit;
    WeightSum table_sum;
    uint32_t compact, tile_bytes, count, cached;
} PackedHeader;
_Static_assert(sizeof(PackedHeader) == 64, "packed header layout");

static void write_at(int fd, const void *data, size_t size, uint64_t offset)
{
    const uint8_t *p = data;
    while (size) {
        ssize_t count = pwrite(fd, p, size, (off_t)offset);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            fail("sidecar write failed");
        offset += count;
        p += count;
        size -= count;
    }
}

static void checked_tile(Stream *s, const Tile *t, int fd, uint64_t pos)
{
    for (unsigned i = 0; i < A7_READ_ATTEMPTS; ++i) {
        if (!a7_read(fd, s->slots[0].data, t->bytes, pos) &&
            a7_check_rows(s->slots[0].data, s->checks + t->check_first,
                          t->bytes / t->rows, t->rows)) {
            (void)a7_discard(fd, pos, t->bytes);
            return;
        }
        fprintf(stderr, "layout_retry offset=%" PRIu64 " attempt=%u\n", pos, i + 1);
        a7_forget(fd, pos, t->bytes);
    }
    fail("tile verification failed");
}

static void pack(Stream *s, const Plan *p, uint64_t source_hash, WeightSum table_sum)
{
    PackedHeader header = {
        .magic = "A7PK\001", .source_hash = source_hash, .length = A7_PAGE,
        .resident = s->cache_payload, .cache_limit = p->cache_limit,
        .table_sum = table_sum, .compact = s->compact, .tile_bytes = s->tile_bytes,
        .count = s->count, .cached = s->cache_count,
    };
    int fd = open(p->layout, p->create ? O_CREAT | O_EXCL | O_RDWR : O_RDONLY, 0600);
    if (fd < 0) {
        perror(p->layout);
        fail("cannot open sidecar");
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (unsigned i = 0; i < s->count; ++i) {
            Tile *t = &s->tiles[i];
            if ((t->cache_at == A7_DISK) != pass)
                continue;
            t->file_offset = header.length;
            if (p->create) {
                checked_tile(s, t, s->fd, t->offset);
                write_at(fd, s->slots[0].data, t->bytes, header.length);
            }
            header.length += t->bytes;
        }
        if (!pass)
            header.length = a7_align(header.length);
    }
    if (p->create) {
        if (fsync(fd))
            fail("cannot sync packed weights");
        (void)a7_discard(fd, 0, 0);
        for (int pass = 0; pass < 2; ++pass) {
            for (unsigned i = 0; i < s->count; ++i) {
                const Tile *t = &s->tiles[i];
                if ((t->cache_at == A7_DISK) == pass)
                    checked_tile(s, t, fd, t->file_offset);
            }
        }
        /* Unfinished files cannot be used as valid sidecars. */
        write_at(fd, &header, sizeof(header), 0);
        if (fsync(fd))
            fail("cannot sync sidecar header");
        fprintf(stderr, "layout_created bytes=%" PRIu64 " verified_tiles=%u\n",
                header.length, s->count);
    }
    PackedHeader actual;
    struct stat info;
    if (fstat(fd, &info) || (uint64_t)info.st_size != header.length ||
        a7_read(fd, &actual, sizeof(actual), 0) || memcmp(&actual, &header, sizeof(header)))
        fail("sidecar does not match model, checksums, tile size or cache limit");
    if (p->cold && a7_discard(fd, 0, 0))
        fail("cannot request a cold sidecar");
    s->matrix_fd = fd;
}

static void preload(Stream *s, const Plan *p)
{
    if (!s->cache_count)
        return;
    if (p->fill == FILL_FIRST) {
        s->first_fill = 1;
        return;
    }
    double start = a7_time();
    if (p->policy <= A7_PREFIX || p->policy == A7_PACKED) {
        uint64_t base = p->policy == A7_PACKED ? A7_PAGE : s->tiles[0].offset;
        for (uint64_t off = 0; off < s->cache_length; off += s->tile_bytes) {
            uint64_t remain = s->cache_length - off;
            size_t n = remain < s->tile_bytes ? (size_t)remain : s->tile_bytes;
            if (a7_read(s->matrix_fd, s->cache + off, n, base + off))
                fail("cannot preload contiguous cache");
            if (p->fill == FILL_CHUNK && a7_discard(s->matrix_fd, base + off, n))
                ++s->advice_errors;
        }
        if (p->fill == FILL_EAGER && a7_discard(s->matrix_fd, base, s->cache_length))
            ++s->advice_errors;
    } else {
        for (unsigned i = 0; i < s->count; ++i) {
            Tile *t = &s->tiles[i];
            if (t->cache_at == A7_DISK)
                continue;
            if (a7_read(s->matrix_fd, s->cache + t->cache_at, t->bytes, t->file_offset))
                fail("cannot preload distributed cache");
            if (a7_discard(s->matrix_fd, t->file_offset, t->bytes))
                ++s->advice_errors;
        }
    }
    s->preload_bytes = s->cache_length;
    s->preload_seconds = a7_time() - start;
}

void a7_stream_plan(Stream *s, const Plan *p, unsigned classifier, uint64_t model_size,
                    uint64_t source_hash, WeightSum table_sum)
{
    if (p->policy == A7_MAP) {
        s->map_length = (size_t)model_size;
        s->mapping = mmap(NULL, s->map_length, PROT_READ, MAP_PRIVATE, s->fd, 0);
        if (s->mapping == MAP_FAILED)
            fail("cannot map model");
        return;
    }
    s->slots[0].data = space(s->tile_bytes);
    if (s->async)
        s->slots[1].data = space(s->tile_bytes);
    place(s, p, classifier);
    if (p->policy == A7_PACKED) {
        pack(s, p, source_hash, table_sum);
        if (p->create)
            return;
    }
    s->pool_bytes = p->pool_bytes;
    if (s->pool_bytes || s->cache_length)
        s->cache = space((size_t)(s->pool_bytes ? s->pool_bytes : s->cache_length));
    preload(s, p);
}
