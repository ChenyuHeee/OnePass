/* Model-free tests of the actual tile map, live addresses and four-token dot. */
#include "dot4.h"
#include <assert.h>
#include <stdio.h>
#ifdef NDEBUG
#error "check requires assertions"
#endif

static uint32_t state=19;
static unsigned sample(unsigned n)
{
    state ^= state<<13;
    state ^= state>>17;
    state ^= state<<5;
    return state%n;
}

static void arithmetic(void)
{
    int lut[A7_FIXED_MAXIMUM_COUNT];
    a7_init_compact_q24(lut);
    PackedInput x[4];
    float factors[4], input[A7_FFN], ref[4], tiled[4];
    CompactBlock w[A7_FFN/A7_GROUP];
    for (unsigned it=0; it<256; ++it) {
        unsigned cols=(it&1) ? A7_DIM : A7_FFN;
        unsigned groups=cols/A7_GROUP;
        for (unsigned t=0; t<4; ++t) {
            for (unsigned i=0; i<cols; ++i)
                input[i] = it<2 ? (float)((int)t-1) : ((int)sample(10001)-5000)/4096.0f;
            factors[t]=a7_quantize(x[t],input,cols);
        }
        for (unsigned g=0; g<groups; ++g) {
            w[g]=(CompactBlock){.maximum=(uint16_t)(118*128+sample(8*128))};
            for (unsigned i=0; i<32; ++i) {
                unsigned a=it<2 ? 15 : sample(15)+1;
                unsigned b=it<2 ? 15 : sample(15)+1;
                w[g].sum+=(int)a+(int)b-16;
                w[g].weights[i]=(uint8_t)(a+16*b);
            }
        }
        if (it%7==2) w[groups-1].maximum=103*128; /* Whole-row FP fallback. */
        if (it%5==3) w[1].maximum=0;
        if (it%11==7) w[2].maximum=A7_FIXED_MAXIMUM_FIRST;
        dot4(tiled,w,x,groups,factors,lut);
        for (unsigned t=0; t<4; ++t) ref[t]=a7_dot_compact_row_fixed(w,x[t],groups,factors[t],lut);
        assert(!memcmp(ref,tiled,sizeof(ref)));
    }
    puts("1024 bitwise dot comparisons passed, including zero and fallback scales");
}

static void inspect(Stream *s, Walk *w, Arena a, const Layout *model, const Layout *other,
                    unsigned p, unsigned previous)
{
    assert(!build_walk(s,w,a,model,other,previous,p));
    unsigned n=previous ? previous : p;
    unsigned index=0,check=A7_VECTORS,bytes=0,kept=0;
    for (unsigned l=0; l<=A7_LAYERS; ++l) {
        int head=(l==A7_LAYERS);
        unsigned at=head ? a.body : l*a.slab;
        unsigned limit=head ? RESIDENT : (l+1)*a.slab-n*KV_ROW;
        for (unsigned f=Q_WEIGHT; f<(head ? Q_WEIGHT+1 : FIELD_COUNT); ++f) {
            Tensor t=head ? model->embedding : model->layer[l][f];
            Tensor back=head ? other->embedding : other->layer[l][f];
            Range range=head ? w->head : w->matrix[l][f];
            unsigned row=0, stride=a7_stored_row_bytes(t.cols,1);
            assert(index==range.first);
            for (; index<range.end; ++index) {
                const Tile *part=s->tiles+index;
                assert(part->rows && part->row==row && part->check_first==check);
                assert(part->offset==t.offset+row*stride && part->offset==part->file_offset);
                assert(part->fallback_offset==back.offset+row*a7_stored_row_bytes(t.cols,0));
                assert(part->bytes==part->rows*stride && part->bytes<=TILE_SIZE);
                if (part->cache_at!=A7_DISK) {
                    assert(!head || previous); /* Producer cannot alias active prefill. */
                    assert(part->cache_at==at);
                    at+=part->bytes;
                    kept+=part->bytes;
                }
                bytes+=part->bytes;
                row+=part->rows;
                check+=part->rows;
            }
            assert(row==t.rows);
        }
        if (head) assert(at==(previous ? RESIDENT : a.body));
        else {
            assert(at<=limit && limit-at<ROW);
            assert((uint8_t*)history(s->cache,a,l,n-1,0)==s->cache+limit);
            assert((uint8_t*)(history(s->cache,a,l,0,1)+A7_KV)==s->cache+(l+1)*a.slab);
        }
    }
    assert(bytes==277853184 && check==A7_CHECKS && kept==s->cache_payload && index==s->count);
}

static void memory(void)
{
    Layout model=a7_stored_layout(1),other=a7_stored_layout(0);
    Stream s;
    Walk w;
    a7_stream_init(&s,-1,-1,1,0,TILE_SIZE,1,NULL);
    s.tiles=calloc(MAX_TILES,sizeof(Tile));
    s.cache=malloc(ARENA);
    assert(s.cache && s.tiles);
    unsigned checked=0,max_slack=0;
    assert(!placement(0).bytes && !placement(1025).bytes);
    for (unsigned p=1; p<=MAX_POSITIONS; ++p) {
        Arena a=placement(p);
        assert(a.body+a.head==RESIDENT && a.head%HEAD_TILE==0 && a.slab*24<=a.body);
        assert(a.bytes<=ARENA && a.bytes>=RESIDENT+WORK_ROW && a.bytes>=a.body+p*WORK_ROW);
        Batch b;
        view(&b,p,s.cache+a.body);
        for (unsigned i=0; i<A7_DIM; ++i) b.x[p-1][i]=(float)(i+p);
        to_decode(&b,s.cache);
        memset(s.cache+a.body,0x7b,a.head);
        for (unsigned i=0; i<A7_DIM; ++i) assert(b.x[0][i]==(float)(i+p));
        inspect(&s,&w,a,&model,&other,p,0);
        inspect(&s,&w,a,&model,&other,p,p);
        inspect(&s,&w,a,&model,&other,p,MAX_POSITIONS);
        for (unsigned n=p; n<=MAX_POSITIONS; ++n) {
            unsigned slack=RESIDENT-n*A7_KV_BYTES-a.head-layer_hot(a,n)*A7_LAYERS;
            assert(slack<A7_LAYERS*ROW);
            if (max_slack<slack) max_slack=slack;
            ++checked;
        }
    }
    assert(checked==524800);
    a7_stream_destroy(&s);
    printf("%u layouts, 3072 complete matrix walks, max unused %u bytes\n",checked,max_slack);
}

int main(void)
{
    arithmetic();
    memory();
    return 0;
}
