/* Produce a stable digestible stream. Does not load a model or run inference. */
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include "joint.h"

int main(void)
{
    assert(!choose(0,1).width && !choose(1,0).width && !choose(2,1024).width);
    for (unsigned p=1; p<=1024; ++p) {
        for (unsigned g=1; g<=1025-p; ++g) {
            Choice c=choose(p,g);
            assert(c.width && c.width<=p && c.pool<=POOL_LIMIT);
            assert(c.pool%4096==0 && c.pool>=24576*(p+g-1));
            assert(c.pool+c.width*TOKEN_SCRATCH<=ARENA_LIMIT);
            printf("%u %u %u %u %" PRIu64 "\n",p,g,c.width,c.pool,c.reads);
        }
    }
    return 0;
}
