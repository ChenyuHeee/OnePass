/* The two ABI labels used by onepass/trace.py now delimit eight outputs.
 * Both sides use interleaved groups. Only the pairing and dot loop change. */
#include "twin.h"
#include <stdio.h>

#define NOINLINE __attribute__((noinline))
static _Alignas(4) CompactBlock w[2*(A7_FFN/A7_GROUP)];
static Activation x[4*(A7_FFN/A7_GROUP)], perm[4*(A7_FFN/A7_GROUP)];
static int table[A7_FIXED_MAXIMUM_COUNT];
static float factor[4], individual[8], joint[8];

NOINLINE void single_four(float *out, const CompactBlock *row, const Activation *in,
                          unsigned groups, const float *scales, const int *lut)
{
    dot4(out,row,in,groups,scales,lut);
    dot4(out+4,row+groups,in,groups,scales,lut);
}

NOINLINE void together_four(float *out, const CompactBlock *row, const Activation *in,
                            unsigned groups, const float *scales, const int *lut)
{
    twin4(out,row,row+groups,in,groups,scales,lut);
}

NOINLINE void after_one(void) { __asm__ volatile ("nop" ::: "memory"); }
NOINLINE void after_four(void) { __asm__ volatile ("nop\nnop" ::: "memory"); }

int main(int argc, char **argv)
{
    if (argc!=2) return 2;
    unsigned groups=(unsigned)atoi(argv[1]);
    if (groups!=14 && groups!=76) return 2;
    a7_init_compact_q24(table);
    for (unsigned g=0;g<groups;++g) {
        for (unsigned u=0;u<2;++u) {
            CompactBlock *b=w+u*groups+g;
            b->maximum=(uint16_t)(124*128+g);
            for (unsigned i=0;i<32;++i) {
                unsigned lo=1+(i+3*g+u)%15, hi=1+(i*7+g+3*u)%15;
                b->weights[i]=(uint8_t)(lo|(hi<<4));
                b->sum+=(int)lo+(int)hi-16;
            }
        }
        for (unsigned t=0;t<4;++t) {
            Activation *p=x+4*g+t,*q=perm+4*g+t;
            for (unsigned i=0;i<32;++i) {
                unsigned a=(15*i+17*g+63*t)%255, b=(3*g+7*i+19*t)%255;
                p->pairs[i]=(a<<16)|b;
                p->sum_bias+=8*(a+b);
                p->fixed_scale=16384-(int)t*128;
            }
            *q=*p;
            for (unsigned i=0;i<32;++i) {
                unsigned a=(i/4)*8+i%4;
                unsigned hi=p->pairs[a/2]>>(a%2==0 ? 16 : 0);
                unsigned lo=p->pairs[a/2+2]>>(a%2==0 ? 16 : 0);
                q->pairs[i]=(hi<<16)|(lo&65535u);
            }
        }
    }
    for (unsigned t=0;t<4;++t) factor[t]=(1+t)*0x1p-46f;
    typedef void (*Kernel)(float *,const CompactBlock *,const Activation *,unsigned,
                           const float *,const int *);
    Kernel volatile one=single_four, four=together_four;
    one(individual,w,x,groups,factor,table);
    after_one();
    four(joint,w,perm,groups,factor,table);
    after_four();
    if (memcmp(individual,joint,sizeof(joint))) return 3;
    printf("groups=%u bits=",groups);
    for (unsigned k=0;k<8;++k) {
        uint32_t bits;
        memcpy(&bits,joint+k,4);
        printf("%08x",bits);
    }
    puts(" identical");
    return 0;
}
