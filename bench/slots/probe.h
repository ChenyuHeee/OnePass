/* Included only in the separate slot-reuse diagnostic build of stream.c.
 * All counters and comparisons run on the consumer. No row contents are logged. */
static unsigned first_slot, rotate_slots, counts[2];

static void probe_start(const Stream *s, unsigned end)
{
    const char *mode = getenv("A7_SLOT_MODE");
    if (!mode || !s->slots[0].data || !s->slots[1].data || s->cache_count ||
        s->tile_bytes != 512u * 1024u || !s->compact || end != s->count || end != 603)
        fail("expected slot experiment with the full compact model");
    if (strcmp(mode, "left") && strcmp(mode, "right") &&
        strcmp(mode, "alternate") && strcmp(mode, "prefetch"))
        fail("unknown slot experiment");
    if (s->async != !strcmp(mode, "prefetch"))
        fail("wrong reader for slot experiment");
    first_slot = !strcmp(mode, "right");
    rotate_slots = s->async || !strcmp(mode, "alternate");
    counts[0] = counts[1] = 0;
}

static unsigned slot_for(unsigned index)
{
    return rotate_slots ? (index & 1u) : first_slot;
}

static void probe_take(const Stream *s, unsigned index, const void *data)
{
    unsigned slot = slot_for(index);
    if (index != counts[0] + counts[1] || s->slots[slot].data != data)
        fail("slot selection or order changed");
    ++counts[slot];
}

static void probe_end(const Stream *s)
{
    if (counts[0] + counts[1] != s->count)
        fail("incomplete slot experiment");
    fprintf(stderr, "slots mode=%s left=%u right=%u bytes=%u\n",
            getenv("A7_SLOT_MODE"), counts[0], counts[1], 2u * s->tile_bytes);
}

static void probe_recover(Stream *s, uint8_t *row, const Tile *tile, unsigned index,
                          WeightSum expected)
{
    uint8_t before[A7_FFN / A7_GROUP * sizeof(CompactBlock)];
    const unsigned bytes = tile->bytes / tile->rows;
    if (bytes > sizeof(before))
        fail("unexpected diagnostic row width");
    memcpy(before, row, bytes);
    recover_row(s, row, tile, index, expected);
    unsigned first = bytes, last = 0, changed = 0, bits = 0, rising = 0;
    for (unsigned i = 0; i < bytes; ++i) {
        unsigned delta = before[i] ^ row[i];
        if (delta) {
            if (!changed)
                first = i;
            last = i;
            ++changed;
            bits += (unsigned)__builtin_popcount(delta);
            rising += (unsigned)__builtin_popcount(delta & row[i]);
        }
    }
    fprintf(stderr, "difference tile=%u slot=%u offset=%u first=%u last=%u "
            "changed=%u bits=%u rising=%u\n",
            (unsigned)(tile - s->tiles), slot_for((unsigned)(tile - s->tiles)),
            index * bytes, first, last, changed, bits, rising);
}
