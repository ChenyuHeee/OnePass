#include "plan.h"

/* Split a tensor at most once in addition to the usual 512 KiB tile cuts.
 * Cache offsets follow payload bytes, not the holes of the model file. */
static int append(Stream *s, Range *dest, Tensor t, Tensor spare, unsigned cached,
                  unsigned base)
{
    unsigned stride = a7_stored_row_bytes(t.cols, 1);
    unsigned other = a7_stored_row_bytes(t.cols, s->fallback_compact);
    if (!t.rows || !stride || stride > TILE_SIZE || cached % stride ||
        cached > t.rows*stride || base > RESIDENT || cached > RESIDENT-base) return -1;
    unsigned resident_rows = cached/stride;
    dest->first = s->count;
    for (unsigned row=0; row < t.rows;) {
        int hot = row < resident_rows;
        unsigned rows = (hot ? resident_rows : t.rows) - row;
        if (rows > TILE_SIZE/stride) rows = TILE_SIZE/stride;
        if (s->count == MAX_TILES) return -1;
        uint64_t offset = t.offset+(uint64_t)row*stride;
        s->tiles[s->count++] = (Tile){
            .offset=offset, .file_offset=offset, .fallback_offset=spare.offset+(uint64_t)row*other,
            .fallback_stride=other, .bytes=rows*stride, .row=row, .rows=rows,
            .check_first=s->check_next+row, .cache_at=hot ? base+row*stride : A7_DISK
        };
        if (hot) ++s->cache_count;
        row += rows;
    }
    dest->end = s->count;
    s->check_next += t.rows;
    s->cache_payload += cached;
    return 0;
}

int build_walk(Stream *s, Walk *w, Arena a, const Layout *model, const Layout *spare,
               unsigned previous, unsigned prompt)
{
    unsigned n = previous ? previous : prompt;
    if (!prompt || prompt > MAX_POSITIONS || n > MAX_POSITIONS ||
        (previous && previous < prompt) || s->worker || s->tile_bytes != TILE_SIZE ||
        !s->compact || a.slab < MAX_POSITIONS*KV_ROW || a.bytes > ARENA ||
        a.head > RESIDENT || a.body != RESIDENT-a.head) return -1;
    s->check_next = A7_VECTORS;
    s->cache_count = s->count = 0;
    s->cache_payload = 0;
    s->first_fill = !previous;
    for (unsigned l=0; l<A7_LAYERS; ++l) {
        unsigned left = layer_hot(a,n);
        unsigned base = l*a.slab;
        for (unsigned f=Q_WEIGHT; f<FIELD_COUNT; ++f) {
            Tensor t = model->layer[l][f];
            unsigned bytes = t.rows*a7_stored_row_bytes(t.cols,1);
            unsigned keep = left < bytes ? left : bytes;
            if (append(s,&w->matrix[l][f],t,spare->layer[l][f],keep,base)) return -1;
            left -= keep;
            base += keep;
        }
        if (left || base+n*KV_ROW > (l+1)*a.slab) return -1;
    }
    /* In prefill the worker may reach the classifier before the last layer
     * retires. Route these reads to the regular slots, never into live scratch.
     * The consumer copies verified head tiles only after to_decode(). */
    if (append(s,&w->head,model->embedding,spare->embedding, previous ? a.head : 0,a.body))
        return -1;
    return s->check_next == A7_CHECKS &&
           s->cache_payload == (uint64_t)A7_LAYERS*layer_hot(a,n)+(previous ? a.head : 0)
           ? 0 : -1;
}
