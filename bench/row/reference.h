/* Head-major scalar attention over an independent chronological array.
 * The source array never shares memory or pointer arithmetic with Rows. */
#include "attention.h"

static void reference_attention(float *out, const float *q, const Record *kv, unsigned count)
{
    float scores[MAX_POSITIONS];
    for (unsigned h=0; h<A7_HEADS; ++h) {
        float maximum=-INFINITY;
        unsigned off=h/7*A7_HEAD;
        for (unsigned p=0; p<count; ++p) {
            float dot=0;
            for (unsigned j=0; j<A7_HEAD; ++j)
                dot+=q[h*A7_HEAD+j]*kv[p][off+j];
            scores[p]=dot*0.125f;
            if (scores[p]>maximum) maximum=scores[p];
        }
        float total=0;
        for (unsigned p=0; p<count; ++p) {
            scores[p]=expf(scores[p]-maximum);
            total+=scores[p];
        }
        float inverse=1.0f/total;
        float *y=out+h*A7_HEAD;
        memset(y,0,A7_HEAD*sizeof(float));
        for (unsigned p=0; p<count; ++p) {
            float frac=scores[p]*inverse;
            for (unsigned j=0; j<A7_HEAD; ++j) y[j]+=frac*kv[p][A7_KV+off+j];
        }
    }
}

static void compare_attention(void)
{
    const unsigned sizes[]={1,2,3,4,5,63,64,65,239,240,241,242,511,512,513,1023,1024};
    static Record kv[MAX_POSITIONS];
    static Scores scores;
    float q[A7_DIM], expected[A7_DIM], actual[A7_DIM];
    uint8_t *owner=malloc(MAX_POSITIONS*KV_ROW+PAD);
    assert(owner);
    uint8_t *end=place_at(owner,0)+MAX_POSITIONS*KV_ROW;
    unsigned runs=0;
    for (unsigned i=0; i<MAX_POSITIONS; ++i)
        for (unsigned j=0; j<2*A7_KV; ++j)
            kv[i][j]=((int)sample(6001)-3000)/1093.0f;
    for (unsigned j=0; j<A7_DIM; ++j) q[j]=((int)sample(8001)-4000)/991.0f;
    for (unsigned i=0; i<sizeof(sizes)/sizeof(*sizes); ++i) {
        unsigned n=sizes[i];
        reference_attention(expected,q,kv,n);
        unsigned cuts[]={0,n-1,n/2,n};
        for (unsigned ci=0; ci<4; ++ci) {
            unsigned start=cuts[ci];
            for (unsigned p=0; p<start; ++p)
                memcpy(end-(p+1)*KV_ROW,kv[p],KV_ROW);
            Record *tail=NULL;
            if (n>start) {
                tail=malloc((n-start)*sizeof(Record));
                assert(tail);
                memcpy(tail,kv+start,(n-start)*sizeof(Record));
            }
            Rows rows={end,tail,start};
            row_attention(actual,q,scores,rows,n);
            assert(!memcmp(expected,actual,sizeof(actual)));
            ++runs;
            free(tail);
        }
    }
    free(owner);
    printf("%u bitwise attention comparisons, %u output floats\n",runs,runs*A7_DIM);
}
