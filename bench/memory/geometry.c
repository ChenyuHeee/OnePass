/* Export actual tile placements without running matvec or loading weight data.
 * The B5 plan is opened against its existing header and the real row index. */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "stream.h"

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

static const char *matrix[] = {"q", "k", "v", "o", "gate", "up", "down"};
enum { CACHE = 64*1024*1024, TILE = 512*1024 };

static void setup(Stream *s, enum Policy policy, const char *path, const CheckHeader *header,
                  Range layers[A7_LAYERS][FIELD_COUNT], unsigned cap)
{
    Layout l = a7_stored_layout(1);
    a7_stream_init(s, -1, -1, 1, 1, TILE, 1, NULL);
    for (int i = 0; i < A7_LAYERS; ++i)
        for (int j = Q_WEIGHT; j < FIELD_COUNT; ++j)
            layers[i][j] = a7_stream_add(s, l.layer[i][j], l.layer[i][j]);
    Range classifier = a7_stream_add(s, l.embedding, l.embedding);
    Plan plan = {.policy = policy, .fill = FILL_FIRST, .cache_limit = cap, .layout = path};
    if (policy == A7_SHARED) {
        plan.pool_bytes = CACHE;
        if (cap == CACHE)
            plan.cache_limit -= a7_kv_capacity(2);
    }
    a7_stream_plan(s, &plan, classifier.first, l.end, header->source_header_hash, header->table_sum);
}

static int64_t address(const Tile *t)
{
    return t->cache_at == A7_DISK ? -1 : (int64_t)t->cache_at;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s COMPACT.sums PACKED.a7layout\n", argv[0]);
        return 2;
    }
    CheckHeader header;
    FILE *sums = fopen(argv[1], "rb");
    if (!sums || fread(&header, sizeof(header), 1, sums) != 1 ||
        memcmp(header.magic, A7_COMPACT_CHECK_MAGIC, sizeof(header.magic))) {
        fprintf(stderr, "expected a compact check index\n");
        return 1;
    }
    fclose(sums);
    Range layer[A7_LAYERS][FIELD_COUNT];
    Stream b3, b4, b5, b6, fixed, paged;
    setup(&b3, A7_PREFIX, NULL, &header, layer, CACHE);
    setup(&b4, A7_BALANCED, NULL, &header, layer, CACHE);
    setup(&b5, A7_PACKED, argv[2], &header, layer, CACHE);
    setup(&b6, A7_SHARED, NULL, &header, layer, CACHE);
    setup(&fixed, A7_BALANCED, NULL, &header, layer, 40*1024*1024);
    setup(&paged, A7_SHARED, NULL, &header, layer, 40*1024*1024);
    assert(fixed.cache_payload == paged.cache_payload);
    assert(b3.cache_payload == b4.cache_payload && b4.cache_payload == b5.cache_payload &&
           b5.cache_payload == b6.cache_payload);
    assert(b3.count == b4.count && b4.count == b5.count && b5.count == b6.count);
    puts("tile,layer,field,row,rows,offset,bytes,prefix_at,balanced_at,shared_at,packed_offset,fixed40_at,paged40_at");
    unsigned l = 0;
    for (unsigned i = 0; i < b3.count; ++i) {
        const Tile *t = &b3.tiles[i];
        while (l < A7_LAYERS && i >= layer[l][DOWN_WEIGHT].end)
            ++l;
        const char *field = "vocab";
        if (l < A7_LAYERS) {
            unsigned j = Q_WEIGHT;
            while (j < FIELD_COUNT && i >= layer[l][j].end)
                ++j;
            assert(j < FIELD_COUNT);
            field = matrix[j-Q_WEIGHT];
        }
        assert(address(&b4.tiles[i]) == address(&b5.tiles[i]));
        assert((address(&b4.tiles[i]) < 0) == (address(&b6.tiles[i]) < 0));
        printf("%u,%u,%s,%u,%u,%" PRIu64 ",%u,%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRIu64 ",%" PRId64 ",%" PRId64 "\n",
               i, l < A7_LAYERS ? l+1 : 0, field, t->row, t->rows, t->offset, t->bytes,
               address(t), address(&b4.tiles[i]), address(&b6.tiles[i]), b5.tiles[i].file_offset,
               address(&fixed.tiles[i]), address(&paged.tiles[i]));
    }
    a7_stream_destroy(&paged);
    a7_stream_destroy(&fixed);
    a7_stream_destroy(&b6);
    a7_stream_destroy(&b5);
    a7_stream_destroy(&b4);
    a7_stream_destroy(&b3);
    return 0;
}
