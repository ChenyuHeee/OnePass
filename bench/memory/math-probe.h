/* Diagnostic only. Included after all of run.c's headers in a temporary copy.
 * Compare matching calls by op and both input bit patterns. The trace is little
 * endian on these three machines. Never link this into the timed runner. */
#include <stdint.h>

typedef struct { uint32_t operation, a, b, result; } A7MathCall;
_Static_assert(sizeof(A7MathCall)==16 && sizeof(float)==4,"probe layout");
static const char *math_name[] = {"powf","sqrtf","cosf","sinf","expf"};
static FILE *math_log;
static FILE *math_diff;
static int recording;
static uint32_t math_count[5], math_diffs[5], math_max[5];
static uint32_t call_count;
static unsigned math_pos;

static uint32_t math_bits(float x)
{
    uint32_t raw;
    memcpy(&raw,&x,sizeof(x));
    return raw;
}

static uint32_t math_order(uint32_t raw)
{
    return raw>>31 ? ~raw : raw|UINT32_C(0x80000000);
}

static void math_finish(void)
{
    if ((!recording && (fgetc(math_log)!=EOF || ferror(math_log) || fclose(math_diff))) || fclose(math_log)) {
        fprintf(stderr,"incomplete trace\n");
        _Exit(19);
    }
    for (unsigned i=0;i<5;++i)
        fprintf(stderr,"function name=%s calls=%u differing=%u max_steps=%u\n",
                math_name[i],math_count[i],math_diffs[i],math_max[i]);
    fprintf(stderr,"math_done calls=%u recording=%d\n",call_count,recording);
}

static float math_event(unsigned op,float a,float b,float value)
{
    if (!math_log) {
        const char *action=getenv("A7_CALLS");
        if (!action)
            return value;
        recording=!strcmp(action,"record");
        const char *path=getenv("A7_TRACE");
        if (!recording && strcmp(action,"replay"))
            exit(12);
        math_log=path?fopen(path,recording?"wbx":"rb"):NULL;
        if (!math_log || atexit(math_finish))
            _Exit(13);
        if (!recording) {
            path=getenv("A7_DIFFERENCES");
            math_diff=path?fopen(path,"wx"):NULL;
            if (!math_diff)
                _Exit(17);
            fputs("pos,call,op,input,native,rv32\n",math_diff);
        }
    }
    A7MathCall cur={op,math_bits(a),math_bits(b),math_bits(value)};
    ++math_count[op];
    ++call_count;
    if (recording) {
        if (fwrite(&cur,sizeof(cur),1,math_log)!=1)
            _Exit(14);
        return value;
    }
    A7MathCall ref;
    if (fread(&ref,sizeof(ref),1,math_log)!=1)
        _Exit(15);
    if (ref.operation!=op || ref.a!=cur.a || ref.b!=cur.b) {
        fprintf(stderr,"input_mismatch call=%u op=%s input=%08x expected=%08x\n",
                call_count,math_name[op],cur.a,ref.a);
        _Exit(16);
    }
    if (ref.result!=cur.result) {
        if (!math_diffs[op])
            fprintf(stderr,"first_math_diff name=%s call=%u a=%08x b=%08x local=%08x rv32=%08x\n",
                    math_name[op],call_count,cur.a,cur.b,cur.result,ref.result);
        ++math_diffs[op];
        if (fprintf(math_diff,"%u,%u,%u,%08x,%08x,%08x\n",math_pos,call_count,op,
                    cur.a,cur.result,ref.result)<0)
            _Exit(18);
        uint32_t x=math_order(ref.result),y=math_order(cur.result);
        uint32_t dist=x>y?x-y:y-x;
        if (dist>math_max[op])
            math_max[op]=dist;
        memcpy(&value,&ref.result,sizeof(value));
    }
    return value;
}

static float probe_powf(float x,float y) { return math_event(0,x,y,powf(x,y)); }
static float probe_sqrtf(float x) { return math_event(1,x,0,sqrtf(x)); }
static float probe_cosf(float x) { return math_event(2,x,0,cosf(x)); }
static float probe_sinf(float x) { return math_event(3,x,0,sinf(x)); }
static float probe_expf(float x) { return math_event(4,x,0,expf(x)); }

#define powf probe_powf
#define sqrtf probe_sqrtf
#define cosf probe_cosf
#define sinf probe_sinf
#define expf probe_expf
