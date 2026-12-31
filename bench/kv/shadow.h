/* Host-only decode replay. Included by a temporary copy of the runner.
   No timing claims. The dense layer is also run as a reference on every step. */
enum { LIMIT = 1024, GROUP = A7_HEADS/A7_KV_HEADS, BLOCK = 4, OUTPUTS = 8 };
static float vocabulary[A7_VOCAB], exact[A7_HEADS][LIMIT];
static float proxy[A7_HEADS][LIMIT];
static unsigned prefill, candidates, keep, targets[OUTPUTS+1], steps, free_run;
static unsigned verified;
static char strategy[16];

typedef struct { double score; unsigned pos; } Rank;

static int order(const void *left, const void *right) {
    const Rank *a = left, *b = right;
    if (a->score != b->score)
        return a->score < b->score ? 1 : -1;
    return (a->pos > b->pos) - (a->pos < b->pos);
}

static void restore(Runner *r, unsigned prompt) {
    prefill = prompt;
    if (scanf("%15s%u%u%u%u", strategy, &candidates, &keep, &steps, &free_run) != 5 ||
        steps > OUTPUTS || !steps || prefill%8 || prefill+steps>LIMIT || !r->stream.pool_bytes ||
        !keep || keep>candidates || candidates>prefill || candidates%BLOCK || free_run>1)
        fail("invalid decode replay setup");
    for (unsigned i = 0; i <= steps; ++i)
        if (scanf("%u", targets+i)!=1 || targets[i]>=A7_VOCAB) fail("invalid teacher ID");
    FILE *fp = fopen("prefix.f32", "rb");
    if (!fp) fail("missing state");
    a7_stream_reserve_kv(&r->stream, prefill);
    for (unsigned p = 0; p < prefill; p += 8)
        for (unsigned l = 0; l < A7_LAYERS; ++l)
            for (unsigned t = p; t < p+8; ++t)
                for (unsigned kind = 0; kind < 2; ++kind)
                    if (fread(kv_row(r,l,t,kind), sizeof(float), A7_KV, fp)!=A7_KV)
                        fail("truncated prefix");
    if (fclose(fp)) fail("prefix close");
}

/* Fuse the sweep of each KV head across seven queries, maintaining each head's
   accumulation order. Reuse a single K or V pointer for the whole group. */
static void grouped(Runner *r, unsigned layer, unsigned n) {
    static float work[GROUP][LIMIT];
    float check[GROUP][A7_HEAD];
    for (unsigned h = 0; h < A7_KV_HEADS; ++h) {
        unsigned base = h*GROUP*A7_HEAD;
        for (unsigned p = 0; p < n; ++p) {
            const float *key = kv_row(r, layer, p, 0)+h*A7_HEAD;
            for (unsigned g = 0; g < GROUP; ++g) {
                const float *q = r->batch.q[0]+base+g*A7_HEAD;
                float dot = 0;
                for (unsigned j = 0; j < A7_HEAD; ++j) dot += q[j]*key[j];
                work[g][p] = dot*0.125f;
            }
        }
        for (unsigned g = 0; g < GROUP; ++g) {
            float max = -INFINITY, total = 0;
            for (unsigned p = 0; p < n; ++p)
                if (work[g][p]>max) max=work[g][p];
            for (unsigned p = 0; p < n; ++p) {
                work[g][p] = expf(work[g][p]-max);
                total += work[g][p];
            }
            float inv = 1.0f/total;
            for (unsigned p = 0; p < n; ++p) work[g][p] *= inv;
        }
        memset(check, 0, sizeof(check));
        for (unsigned p = 0; p < n; ++p) {
            const float *v = kv_row(r,layer,p,1)+h*A7_HEAD;
            for (unsigned g = 0; g < GROUP; ++g)
                for (unsigned j = 0; j < A7_HEAD; ++j)
                    check[g][j] += work[g][p]*v[j];
        }
        if (memcmp(check,r->batch.att[0]+base,sizeof(check))) fail("GQA differs from dense");
        memcpy(r->batch.att[0]+base,check,sizeof(check));
        verified += GROUP;
    }
}

/* Rebuild the prefix index for this host probe. Future keys are never inspected.
   Store scale and origin per channel and calibrate on the prefix only. */
static void scan(Runner *r, unsigned l, unsigned n) {
    float lo[A7_KV], hi[A7_KV], scale[A7_KV];
    for (unsigned j=0; j<A7_KV; ++j) { lo[j]=INFINITY; hi[j]=-INFINITY; }
    for (unsigned p=0; p<prefill; ++p) {
        const float *k=kv_row(r,l,p,0);
        for (unsigned j=0; j<A7_KV; ++j) {
            if (k[j]<lo[j]) lo[j]=k[j];
            if (k[j]>hi[j]) hi[j]=k[j];
        }
    }
    for (unsigned j=0; j<A7_KV; ++j)
        scale[j]=hi[j]>lo[j] ? (hi[j]-lo[j])/15.0f : 1.0f;
    for (unsigned p=0; p<n; ++p) {
        const float *k=kv_row(r,l,p,0);
        float decoded[A7_KV];
        for (unsigned j=0; j<A7_KV; ++j) {
            float code=nearbyintf((k[j]-lo[j])/scale[j]);
            if (code<0) code=0;
            if (code>15) code=15;
            volatile float scaled=code*scale[j];
            decoded[j]=scaled+lo[j];
        }
        for (unsigned h=0; h<A7_HEADS; ++h) {
            const float *q=r->batch.q[0]+h*A7_HEAD;
            float score=0;
            for (unsigned j=0; j<A7_HEAD; ++j) {
                volatile float product=q[j]*decoded[(h/GROUP)*A7_HEAD+j];
                score += product;
            }
            proxy[h][p]=score*0.125f;
        }
    }
}

static void common_blocks(unsigned n, uint8_t *allowed) {
    unsigned count=(n+BLOCK-1)/BLOCK;
    Rank blocks[LIMIT/BLOCK];
    for (unsigned i=0; i<count; ++i) blocks[i]=(Rank){0,i};
    for (unsigned h=0; h<A7_HEADS; ++h) {
        double total=0, mx=-INFINITY, buf[LIMIT];
        for (unsigned p=0; p<n; ++p) if (proxy[h][p]>mx) mx=proxy[h][p];
        for (unsigned p=0; p<n; ++p) {
            buf[p]=exp(proxy[h][p]-mx);
            total+=buf[p];
        }
        for (unsigned p=0; p<n; ++p) blocks[p/BLOCK].score+=buf[p]/total;
    }
    qsort(blocks,count,sizeof(*blocks),order);
    for (unsigned i=0; i<candidates/BLOCK; ++i)
        memset(allowed+blocks[i].pos*BLOCK,1,BLOCK);
}

static void replace_attention(Runner *r, unsigned layer, unsigned n) {
    if (!strcmp(strategy,"dense")) return;
    if (!strcmp(strategy,"grouped")) { grouped(r,layer,n); return; }
    int all=!strcmp(strategy,"oracle"), shared=!strcmp(strategy,"shared");
    if (!all && !shared && strcmp(strategy,"rows")) fail("unknown replay method");
    uint8_t allowed[LIMIT]={0};
    if (!all) scan(r,layer,n);
    if (shared) common_blocks(n,allowed);
    for (unsigned h=0; h<A7_HEADS; ++h) {
        Rank items[LIMIT];
        if (!shared && !all) {
            for (unsigned p=0; p<n; ++p) items[p]=(Rank){proxy[h][p],p};
            qsort(items,n,sizeof(*items),order);
            memset(allowed,0,n);
            for (unsigned i=0; i<candidates; ++i) allowed[items[i].pos]=1;
        }
        unsigned m=0;
        for (unsigned p=0; p<n; ++p)
            if (all || allowed[p]) items[m++]=(Rank){exact[h][p],p};
        if (m<keep) fail("not enough positions");
        qsort(items,m,sizeof(*items),order);
        uint8_t chosen[LIMIT]={0};
        for (unsigned i=0; i<keep; ++i) chosen[items[i].pos]=1;
        float maximum=items[0].score, total=0, mass[LIMIT];
        for (unsigned p=0; p<n; ++p) if (chosen[p]) {
            mass[p]=expf(exact[h][p]-maximum);
            total+=mass[p];
        }
        float inv=1.0f/total, *out=r->batch.att[0]+h*A7_HEAD;
        memset(out,0,A7_HEAD*sizeof(*out));
        for (unsigned p=0; p<n; ++p) if (chosen[p]) {
            const float *v=kv_row(r,layer,p,1)+(h/GROUP)*A7_HEAD;
            float fraction=mass[p]*inv;
            for (unsigned j=0; j<A7_HEAD; ++j) out[j]+=fraction*v[j];
        }
    }
}

static double nll(float maximum, unsigned target) {
    double total=0;
    for (unsigned i=0; i<A7_VOCAB; ++i) total+=exp((double)vocabulary[i]-maximum);
    return log(total)+(double)maximum-vocabulary[target];
}
