#ifndef A7_ROW_ATTENTION_H
#define A7_ROW_ATTENTION_H
#include "plan.h"
#include <math.h>

/* One token record has K0 K1 V0 V1, each a 64-float vector. Consecutive
 * positions share a bank row when both are stored in the same region.
 * A decode pair may straddle historical KV and the current projection. */
typedef float Record[2*A7_KV];
typedef float Scores[MAX_POSITIONS][A7_HEADS];
typedef struct {
    const uint8_t *end;
    const Record *batch;
    unsigned start;
} Rows;

static inline const float *record_at(Rows r, unsigned p)
{
    return p < r.start ? (const float *)(r.end - (p+1)*KV_ROW) : r.batch[p-r.start];
}

static inline unsigned offset_for(unsigned h)
{
    return (h/(A7_HEADS/A7_KV_HEADS))*A7_HEAD;
}

/* Visit the two positions together, across all seven consumers of each
 * KV head. Preserve the scalar order of every FP32 reduction, including
 * the softmax. An odd tail accesses exactly one live record. */
static void row_attention(float *restrict out, const float *restrict q,
                          Scores scores, Rows rows, unsigned count)
{
    float peak[A7_HEADS], sum[A7_HEADS] = {0}, inv[A7_HEADS];
    for (unsigned h=0; h<A7_HEADS; ++h) peak[h] = -INFINITY;
    unsigned p=0;
    for (; p+1<count; p+=2) {
        const float *k0=record_at(rows,p), *k1=record_at(rows,p+1);
        for (unsigned h=0; h<A7_HEADS; ++h) {
            unsigned off=offset_for(h);
            const float *query=q+h*A7_HEAD;
            float a=0.0f, b=0.0f;
            for (unsigned j=0; j<A7_HEAD; ++j) {
                a += query[j]*k0[off+j];
                b += query[j]*k1[off+j];
            }
            a*=0.125f;
            scores[p][h]=a;
            b*=0.125f;
            scores[p+1][h]=b;
            if (a > peak[h]) peak[h]=a;
            if (b > peak[h]) peak[h]=b;
        }
    }
    if (p<count) {
        const float *k=record_at(rows,p);
        for (unsigned h=0; h<A7_HEADS; ++h) {
            unsigned off=offset_for(h);
            float a=0.0f;
            for (unsigned j=0; j<A7_HEAD; ++j) a += q[h*A7_HEAD+j]*k[off+j];
            a*=0.125f;
            scores[p][h]=a;
            if (a > peak[h]) peak[h]=a;
        }
    }
    for (p=0; p<count; ++p) {
        for (unsigned h=0; h<A7_HEADS; ++h) {
            float s=expf(scores[p][h]-peak[h]);
            scores[p][h]=s;
            sum[h]+=s;
        }
    }
    for (unsigned h=0; h<A7_HEADS; ++h) inv[h]=1.0f/sum[h];
    memset(out,0,A7_DIM*sizeof(float));
    for (p=0; p+1<count; p+=2) {
        const float *v0=record_at(rows,p)+A7_KV, *v1=record_at(rows,p+1)+A7_KV;
        for (unsigned h=0; h<A7_HEADS; ++h) {
            unsigned off=offset_for(h);
            float a=scores[p][h]*inv[h], b=scores[p+1][h]*inv[h];
            float *y=out+h*A7_HEAD;
            for (unsigned j=0; j<A7_HEAD; ++j)
                y[j]=(y[j]+a*v0[off+j])+b*v1[off+j];
        }
    }
    if (p<count) {
        const float *v=record_at(rows,p)+A7_KV;
        for (unsigned h=0; h<A7_HEADS; ++h) {
            unsigned off=offset_for(h);
            float a=scores[p][h]*inv[h];
            for (unsigned j=0; j<A7_HEAD; ++j) out[h*A7_HEAD+j]+=a*v[off+j];
        }
    }
}
#endif
