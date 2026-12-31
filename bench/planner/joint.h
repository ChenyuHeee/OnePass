/* Request-level policy. Every retained tensor uses the same pool until exit.
   Count the fixed scratch allowance explicitly, even on a smaller ABI. */
#ifndef A7_JOINT_H
#define A7_JOINT_H
#include <stdint.h>

enum { TOKEN_SCRATCH=34964, FIXED_BYTES=8u<<20, POOL_LIMIT=64u<<20, ARENA_LIMIT=72u<<20 };

typedef struct {
    unsigned width, pool;
    uint64_t reads;
} Choice;

static inline Choice choose(unsigned p,unsigned g)
{
    Choice best={0,0,UINT64_MAX};
    if (!p || !g || p>1024 || g>1025-p) return best;
    /* A width fixes the largest legal pool. A small first batch minimizes
       the previous lengths. Keep the smaller workspace on a byte tie. */
    for (unsigned k=1; k<=p; ++k) {
        unsigned pool=(ARENA_LIMIT-TOKEN_SCRATCH*k)&~4095u;
        if (pool>POOL_LIMIT) pool=POOL_LIMIT;
        unsigned b=(p+k-1)/k, d=g-1, f=b+d;
        uint64_t prev=(uint64_t)(f-1)*p-(uint64_t)k*b*(b-1)/2+(d ? d*(d-1)/2 : 0);
        uint64_t reads=201277440ull*f+76575744ull*g-(uint64_t)(f-1)*pool+24576ull*prev;
        if (reads<best.reads) best=(Choice){k,pool,reads};
    }
    return best;
}
#endif
