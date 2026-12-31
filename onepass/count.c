/* Standalone RV32 instruction accounting. Two functions, identical ABI, inputs
 * and outputs. We count the instructions from function entry through return,
 * including soft-float routines. No disk, profiling counters or time readings. */
#include "dot4.h"
#include <stdio.h>

#define NOINLINE __attribute__((noinline))
static CompactBlock w[A7_FFN/A7_GROUP];
static PackedInput x[4];
static int table[A7_FIXED_MAXIMUM_COUNT];
static float factor[4], individual[4], joint[4];

NOINLINE void single_four(float *out, const CompactBlock *row, const PackedInput *in,
                          unsigned groups, const float *scales, const int *lut)
{
    for (unsigned t=0;t<4;++t)
        out[t]=a7_dot_compact_row_fixed(row,in[t],groups,scales[t],lut);
}

NOINLINE void together_four(float *out, const CompactBlock *row, const PackedInput *in,
                            unsigned groups, const float *scales, const int *lut)
{
    dot4(out,row,in,groups,scales,lut);
}

/* An empty noinline boundary makes completion visible in the guest PC log.
 * Prevent interprocedural call substitution or identical-code folding. */
NOINLINE void after_one(void) { __asm__ volatile ("nop" ::: "memory"); }
NOINLINE void after_four(void) { __asm__ volatile ("nop\nnop" ::: "memory"); }

int main(int argc, char **argv)
{
    if (argc!=2) return 2;
    unsigned groups=(unsigned)atoi(argv[1]);
    if (groups!=14 && groups!=76) return 2;
    a7_init_compact_q24(table);
    for (unsigned g=0;g<groups;++g) {
        w[g].maximum=(uint16_t)(124*128+g);
        for (unsigned i=0;i<32;++i) {
            unsigned lo=1+(i+3*g)%15, hi=1+(i*7+g)%15;
            w[g].weights[i]=(uint8_t)(lo|(hi<<4));
            w[g].sum+=(int)lo+(int)hi-16;
            for (unsigned t=0;t<4;++t) {
                unsigned a=(15*i+17*g+63*t)%255, b=(3*g+7*i+19*t)%255;
                x[t][g].pairs[i]=(a<<16)|b;
                x[t][g].sum_bias+=8*(a+b);
                x[t][g].fixed_scale=16384-(int)t*128;
            }
        }
    }
    for (unsigned t=0;t<4;++t) factor[t]=(1+t)*0x1p-46f;
    /* Calls go through identical volatile pointers to avoid specialization. */
    typedef void (*Kernel)(float *,const CompactBlock *,const PackedInput *,unsigned,
                           const float *,const int *);
    Kernel volatile one=single_four, four=together_four;
    one(individual,w,x,groups,factor,table);
    after_one();
    four(joint,w,x,groups,factor,table);
    after_four();
    if (memcmp(individual,joint,sizeof(joint))) return 3;
    printf("groups=%u bits=",groups);
    for (unsigned t=0;t<4;++t) {
        uint32_t bits;
        memcpy(&bits,joint+t,4);
        printf("%08x",bits);
    }
    puts(" identical");
    return 0;
}
