/* The gate output need not coexist with attention's temporaries. K and V
   live across both stages until they are committed at the layer boundary. */
#include "joint.h"

typedef struct {
    float (*x)[A7_DIM], (*k)[A7_KV], (*v)[A7_KV], *scales;
    float (*cos)[A7_HEAD / 2], (*sin)[A7_HEAD / 2];
    Activation (*quant)[A7_FFN / A7_GROUP];
    float (*gate)[A7_FFN];
    float (*norm)[A7_DIM], (*q)[A7_DIM], (*att)[A7_DIM], (*projected)[A7_DIM];
    unsigned width;
} Batch;

_Static_assert(4*A7_DIM<=A7_FFN, "shared scratch layout");
_Static_assert((A7_DIM+2*A7_KV+1+A7_HEAD+A7_FFN)*sizeof(float)
               +A7_FFN/A7_GROUP*sizeof(Activation)==TOKEN_SCRATCH,"workspace accounting");
_Static_assert(_Alignof(Activation)<=4,"activation alignment");

static void init_batch(Batch *b,unsigned width)
{
    b->width=width;
    unsigned char *start=malloc((size_t)width*TOKEN_SCRATCH);
    if (!start) { perror("batch allocation"); exit(EXIT_FAILURE); }
    unsigned char *next=start;
#define SLICE(field) do { b->field=(void *)next; next+=width*sizeof(*b->field); } while (0)
    SLICE(x); SLICE(k); SLICE(v); SLICE(scales); SLICE(cos); SLICE(sin); SLICE(quant);
    unsigned char *shared=next;
    SLICE(gate);
    if (next!=start+width*TOKEN_SCRATCH) abort();
    next=shared;
    SLICE(norm); SLICE(q); SLICE(att); SLICE(projected);
    if (next>start+width*TOKEN_SCRATCH) abort();
#undef SLICE
}

/* Consume each UP row directly instead of storing a second FFN matrix.
   The input activations and the gate result are distinct. */
static inline void apply_up(Batch *b,unsigned t,unsigned row,float up)
{
    float value=b->gate[t][row];
    b->gate[t][row]=value/(1.0f+expf(-value))*up;
}
