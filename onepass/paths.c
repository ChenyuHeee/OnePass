/* Count the scale paths of actual compact rows. No weights or activations
 * are exported. The caller also records the model and table file hashes. */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "kernel.h"
#include "weights-check.h"
#include <stdio.h>
#include <stdlib.h>

static WeightSum checks[A7_CHECKS];
static unsigned next=A7_VECTORS;
static int lut[A7_FIXED_MAXIMUM_COUNT];

static void tensor(FILE *file, unsigned layer, const char *name, Tensor t)
{
    _Alignas(4) CompactBlock row[A7_FFN/A7_GROUP];
    unsigned groups=t.cols/A7_GROUP, zero=0, fallback=0, prefix=0;
    if (groups>A7_FFN/A7_GROUP || fseeko(file,(off_t)t.offset,SEEK_SET)) exit(2);
    for (unsigned i=0;i<t.rows;++i) {
        if (fread(row,sizeof(*row),groups,file)!=groups || next>=A7_CHECKS ||
            !a7_same_sum(a7_weight_sum(row,groups*sizeof(*row)),checks[next++])) exit(3);
        int fixed=1;
        for (unsigned g=0;g<groups;++g) {
            if (!row[g].maximum) { ++zero; continue; }
            if (!fixed) continue;
            unsigned index=(unsigned)row[g].maximum-A7_FIXED_MAXIMUM_FIRST;
            if (index>=A7_FIXED_MAXIMUM_COUNT || lut[index]<0) {
                ++fallback;
                fixed=0;
            } else {
                ++prefix;
            }
        }
    }
    /* Scalar evaluates a prefix then the entire row on an exception. The
     * assembly loop first computes all raw sums, even for zero-scale groups. */
    unsigned scalar=32*(prefix+groups*fallback);
    unsigned four=32*(groups*t.rows+4*groups*fallback);
    printf("%u,%s,%u,%u,%u,%u,%u,%u,%u\n",layer,name,t.rows,groups,zero,fallback,prefix,
           scalar,layer ? four : 0);
}

int main(int argc,char **argv)
{
    if (argc!=3) return 1;
    FILE *model=fopen(argv[1],"rb"), *sums=fopen(argv[2],"rb");
    ModelHeader mh;
    CheckHeader ch;
    Layout m=a7_stored_layout(1);
    if (!model || !sums || fread(&mh,sizeof(mh),1,model)!=1 || fread(&ch,sizeof(ch),1,sums)!=1 ||
        memcmp(mh.magic,A7_COMPACT_MAGIC,sizeof(mh.magic)) || mh.length!=m.end ||
        memcmp(ch.magic,A7_COMPACT_CHECK_MAGIC,sizeof(ch.magic)) ||
        mh.source_header_hash!=ch.source_header_hash || fread(checks,sizeof(checks),1,sums)!=1 ||
        !a7_same_sum(ch.table_sum,a7_weight_sum(checks,sizeof(checks)))) return 2;
    fclose(sums);
    a7_init_compact_q24(lut);
    const char *names[]={"q","k","v","o","gate","up","down"};
    puts("layer,matrix,rows,groups_per_row,zero_groups,fallback_rows,fixed_products,scalar_pairs,four_pairs");
    for (unsigned l=0;l<A7_LAYERS;++l)
        for (unsigned f=Q_WEIGHT;f<FIELD_COUNT;++f)
            tensor(model,l+1,names[f-Q_WEIGHT],m.layer[l][f]);
    tensor(model,0,"head",m.embedding);
    return next==A7_CHECKS && !fclose(model) && !ferror(stdout) ? 0 : 3;
}
