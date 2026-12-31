/* Keep the size of every B6 cache slot and its eviction position. Assign a
   same-sized, as yet unplaced tile to the layer holding the fewest bytes. */
static void allocate_by_bytes(Stream *s, unsigned classifier)
{
    if (!s->cache_count) return;
    unsigned width=classifier/A7_LAYERS;
    unsigned assigned[A7_LAYERS]={0}, count[A7_LAYERS]={0}, end=0;
    for (unsigned i=0;i<classifier;++i) s->tiles[i].cache_at=A7_DISK;
    for (unsigned j=0;j<s->cache_count;++j) {
        unsigned bytes=s->tiles[s->eviction_order[j]].bytes, pick=classifier;
        unsigned layer=0;
        for (unsigned l=0;l<A7_LAYERS;++l) {
            if (pick!=classifier && (assigned[l]>assigned[layer] ||
                (assigned[l]==assigned[layer] && count[l]>=count[layer]))) continue;
            for (unsigned i=l*width;i<(l+1)*width;++i) {
                if (s->tiles[i].bytes==bytes && s->tiles[i].cache_at==A7_DISK) {
                    pick=i;
                    layer=l;
                    break;
                }
            }
        }
        if (pick==classifier) fail("missing tile of required size");
        assigned[layer]+=bytes;
        ++count[layer];
        s->tiles[pick].cache_at=end;
        s->eviction_order[j]=pick;
        end+=bytes;
        fprintf(stderr,"placement slot=%u tile=%u size=%u end=%u layer=%u\n",
                j,pick,bytes,end,layer+1);
    }
    if (end!=s->cache_payload || end!=s->cache_length) fail("different residency budget");
}
