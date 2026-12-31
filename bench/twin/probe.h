/* Allocate these arrays only when explicitly running the in-memory probe.
 * Quantize before timing. E and I use the same x, w and output addresses. */
#ifndef A7_TWIN_PROBE_H
#define A7_TWIN_PROBE_H
#include "twin.h"
#include "profile.h"
#include <stdio.h>

static unsigned twin_random(unsigned *state)
{
    *state=*state*1664525u+1013904223u;
    return *state >> 8;
}

static int twin_probe(void)
{
    enum { columns=A7_FFN, batch=64, rows=96, stride=A7_FFN/A7_GROUP };
    struct Test {
        Activation x[batch*stride];
        CompactBlock w[rows*stride];
        float factor[batch], ref[batch][rows], output[batch][rows];
        int lut[A7_FIXED_MAXIMUM_COUNT];
    } *p=NULL;
    if (posix_memalign((void **)&p,4096,sizeof(*p))) return 2;
    a7_init_compact_q24(p->lut);
    unsigned state=8317;
    printf("shape tokens=%d rows=%d seed=%u\n",batch,rows,state);
    for (unsigned which=0; which<2; ++which) {
        unsigned cols=which ? columns : A7_DIM, groups=cols/A7_GROUP;
        for (unsigned i=0; i<rows*groups; ++i) {
            CompactBlock *w=p->w+i;
            w->maximum=(uint16_t)(121*128+twin_random(&state)%512);
            w->sum=0;
            for (unsigned j=0; j<A7_GROUP/2; ++j) {
                unsigned a=twin_random(&state)%15+1, b=twin_random(&state)%15+1;
                w->weights[j]=(uint8_t)(a|(b<<4));
                w->sum+=(int)(a+b)-16;
            }
        }
        unsigned seed=state;
        for (unsigned pass=0; pass<4; ++pass) {
            int dual=pass==1 || pass==2;
            state=seed;
            for (unsigned t=0; t<batch; ++t) {
                float in[columns];
                for (unsigned j=0; j<cols; ++j)
                    in[j]=((int)(twin_random(&state)%16385)-8192)*0x1p-11f;
                Activation *q=p->x+(t/4)*4*stride+t%4;
                p->factor[t]=a7_quantize_order(q,in,cols,4,dual);
                if (!pass) {
                    PackedInput x;
                    float scale=a7_quantize(x,in,cols);
                    for (unsigned j=0; j<rows; ++j)
                        p->ref[t][j]=a7_dot_compact_row_fixed(p->w+j*groups,x,groups,scale,p->lut);
                }
            }
            memset(p->output,0,sizeof p->output);
            double start=a7_time();
            for (unsigned r=0; r<rows; r+=4) {
                for (unsigned t=0; t<batch; t+=4) {
                    const Activation *x=p->x+t*stride;
                    if (dual) {
                        for (unsigned j=0; j<4; j+=2) {
                            float values[8];
                            const CompactBlock *w=p->w+(r+j)*groups;
                            twin4(values,w,w+groups,x,groups,p->factor+t,p->lut);
                            for (unsigned u=0; u<2; ++u)
                                for (unsigned l=0; l<4; ++l)
                                    p->output[t+l][r+j+u]=values[4*u+l];
                        }
                    } else {
                        for (unsigned j=0; j<4; ++j) {
                            float values[4];
                            dot4(values,p->w+(r+j)*groups,x,groups,p->factor+t,p->lut);
                            for (unsigned l=0; l<4; ++l) p->output[t+l][r+j]=values[l];
                        }
                    }
                }
            }
            double elapsed=a7_time()-start;
            if (memcmp(p->output,p->ref,sizeof p->ref)) { free(p); return 3; }
            printf("probe width=%u pass=%u mode=%s seconds=%.6f equal=%d\n",
                   cols,pass<2 ? 1 : 2,dual ? "twin" : "single",elapsed,batch*rows);
        }
    }
    free(p);
    return 0;
}
#endif
