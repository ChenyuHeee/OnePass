/* Isolated layer-1 QK -> softmax -> PV. Use the original Q4 projection code.
   Real layer-1 inputs from repeating the eight positions of the context stress. */
#define main ordinary_runner_main
#include "run.c"
#undef main

enum { LIMIT=1024, GROUP=A7_HEADS/A7_KV_HEADS, HALF=LIMIT*A7_KV*A7_LAYERS*2 };
static uint16_t *half;
static unsigned ids[8] = {12522,5193,264,882,11,1052,572,264};
static float queries[8][A7_DIM];
static uint16_t *compact_row(unsigned layer, unsigned p, unsigned kind) {
    return half+HALF-((p/4)+1)*4*2*A7_LAYERS*A7_KV
           + ((2*layer+kind)*4+p%4)*A7_KV;
}

static inline float *unpack(unsigned layer,unsigned p,unsigned kind,unsigned off,float *line) {
    const uint16_t *x=compact_row(layer,p,kind)+off;
    for (unsigned j=0; j<A7_HEAD; ++j) {
        uint32_t word=(uint32_t)x[j]<<16;
        memcpy(line+j,&word,sizeof(word));
    }
    return line;
}

#include "loops.h"

static void project(Runner *r) {
    Batch *b=&r->batch;
    for (unsigned i=0; i<8; ++i) {
        CompactBlock row[A7_DIM/A7_GROUP];
        WeightSum sum=r->checks[r->embedding_checks+ids[i]];
        if (a7_stream_read_row(&r->stream,row,r->layout.embedding,r->fallback_embedding,
                               ids[i],sum)) fail("bad embedding");
        a7_unpack_compact_row(b->x[i], row,A7_DIM);
        rmsnorm(b->norm[i], b->x[i], r->layers[0].input_norm);
    }
    const Range *range=r->ranges[0];
    a7_stream_start(&r->stream,range[V_WEIGHT].end);
    prepare(b,A7_DIM,b->norm,8);
    matvec(r,range[Q_WEIGHT],A7_DIM,b->q,A7_DIM,8);
    matvec(r,range[K_WEIGHT],A7_KV,b->k,A7_DIM,8);
    matvec(r,range[V_WEIGHT],A7_KV,b->v,A7_DIM,8);
    a7_stream_finish(&r->stream);
    memcpy(queries,b->q,sizeof(queries));
}

static void angles(Runner *r,unsigned p) {
    for (unsigned j=0; j<A7_HEAD/2; ++j) {
        float angle=(float)p*r->invfreq[j];
        r->batch.cos[0][j]=cosf(angle);
        r->batch.sin[0][j]=sinf(angle);
    }
}

static void populate(Runner *r) {
    a7_stream_reserve_kv(&r->stream,LIMIT);
    for (unsigned p=0; p<LIMIT; ++p) {
        float *k=kv_row(r,0,p,0), *v=kv_row(r,0,p,1);
        for (unsigned j=0; j<A7_KV; ++j) {
            k[j]=r->batch.k[p%8][j]+r->layers[0].k_bias[j];
            v[j]=r->batch.v[p%8][j]+r->layers[0].v_bias[j];
        }
        angles(r,p);
        for (unsigned h=0; h<A7_KV_HEADS; ++h)
            rotary(k+h*A7_HEAD,r->batch.cos[0],r->batch.sin[0]);
        for (unsigned kind=0; kind<2; ++kind) {
            uint16_t *dst=compact_row(0,p,kind);
            const float *src=kind?v:k;
            for (unsigned j=0; j<A7_KV; ++j) {
                uint32_t bits;
                memcpy(&bits,src+j,sizeof(bits));
                dst[j]=(bits+0x7fffu+((bits>>16)&1))>>16;
            }
        }
    }
}

typedef void (*Kernel)(Runner *,unsigned,unsigned);
static const Kernel kernels[4]={heads_f32,group_f32,heads_b16,group_b16};
static const char *names[4]={"heads32","group32","heads16","group16"};
static const unsigned order[4][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};

static uint32_t digest(const float *y) {
    uint32_t result=2166136261u;
    for (unsigned i=0; i<A7_DIM; ++i) {
        uint32_t x;
        if (!isfinite(y[i])) fail("non-finite output");
        memcpy(&x,y+i,sizeof(x));
        result=(result^x)*16777619u;
    }
    return result;
}

static void experiment(Runner *r, unsigned n) {
    Batch *b=&r->batch;
    float y[2][A7_DIM];
    unsigned p=n-1;
    angles(r,p);
    memcpy(b->q[0],queries[p%8],sizeof(b->q[0]));
    if (p%8) {
        memcpy(b->k[0],b->k[p%8],sizeof(b->k[0]));
        memcpy(b->v[0],b->v[p%8],sizeof(b->v[0]));
    }
    /* The original function writes K/V, applies query bias + RoPE and
       supplies the bit reference. The timed calls operate on prepared QKV. */
    attention(r,0,0,p);
    float *out=b->att[0];
    memcpy(y[0],out,sizeof(y[0]));
    for (unsigned m=0; m<4; ++m) {
        kernels[m](r,0,n);
        if (m==2) memcpy(y[1],out,sizeof(y[1]));
        if (memcmp(out,y[m/2],sizeof(y[0]))) fail("different warmup output");
    }
    double err=0,den=0;
    for (unsigned j=0; j<A7_DIM; ++j) {
        double a=y[0][j], diff=a-y[1][j];
        err+=diff*diff;
        den+=a*a;
    }
    printf("ref n=%u fp32=%08" PRIx32 " bf16=%08" PRIx32 " relative=%.9g\n",
           n,digest(y[0]),digest(y[1]),sqrt(err/den));
    for (unsigned round=0; round<4; ++round) {
        for (unsigned slot=0; slot<4; ++slot) {
            unsigned m=order[round][slot];
            Kernel fn=kernels[m];
            double start=a7_time();
            fn(r,0,n);
            double elapsed=a7_time()-start;
            if (memcmp(out,y[m/2],sizeof(y[0]))) fail("different timed output");
            printf("time n=%u round=%u slot=%u kernel=%s us=%.3f hash=%08" PRIx32 "\n",
                   n,round+1,slot+1,names[m],elapsed*1e6,digest(out));
        }
    }
}

int main(int argc,char **argv) {
    if (argc!=4) fail("supply compact, sums, fallback");
    int a=open(argv[1],O_RDONLY), b=open(argv[3],O_RDONLY);
    if (a<0 || b<0) fail("missing model");
    setvbuf(stdout,NULL,_IOLBF,0);
    Runner *r=allocate(1,sizeof(*r));
    half=allocate(HALF,sizeof(*half));
    Plan plan={.policy=A7_SHARED,.pool_bytes=24*MIB,.cache_limit=0};
    initialize(r,a,b,argv[2],LIMIT,512*1024,80,0,&plan,8);
    if (!r->stream.compact || r->stream.cache_length) fail("wrong placement");
    project(r);
    populate(r);
    printf("setup n=%u weights=%" PRIu64 " fp32_offset=%u bf16_offset=%u retries=%u fallback=%u\n",
           LIMIT,r->stream.streamed_bytes,(unsigned)((uintptr_t)r->stream.cache%4096),
           (unsigned)((uintptr_t)half%4096),r->stream.retries,r->stream.fallback_rows);
    experiment(r,65);
    experiment(r,256);
    experiment(r,1024);
    puts("finished samples=48 equal=48");
    a7_stream_destroy(&r->stream);
    close(a); close(b);
    free(r->scores); free(r->checks); free(r); free(half);
    return 0;
}
