#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include "dot4.h"
#include "profile.h"

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

enum { TOP = 5, MIB = 1024 * 1024 };

typedef struct {
    float input_norm[A7_DIM], post_norm[A7_DIM];
    float q_bias[A7_DIM], k_bias[A7_KV], v_bias[A7_KV];
} Layer;

typedef struct {
    int id;
    float logit;
} Candidate;

typedef struct {
    Layout layout;
    Layout spare;
    Arena arena;
    Layer layers[A7_LAYERS];
    float final_norm[A7_DIM], invfreq[A7_HEAD / 2];
    int compact_q24[A7_FIXED_MAXIMUM_COUNT];
    Walk walk;
    Stream stream;
    Batch batch;
    unsigned prompt, batch_start;
    int progress, profile;
    uint64_t estimated;
    uint32_t logits_sum[2];
    WeightSum *checks;
    float scores[MAX_POSITIONS];
    double compute_seconds;
    Candidate top[TOP];
} Runner;

static void fail(const char *reason)
{
    fprintf(stderr, "a7-qwen-onepass: %s\n", reason);
    exit(EXIT_FAILURE);
}

static unsigned argument(const char *value, unsigned low, unsigned high)
{
    char *end;
    errno = 0;
    unsigned long number = strtoul(value, &end, 10);
    if (errno || end == value || *end || number < low || number > high)
        fail("numeric argument is outside its allowed range");
    return (unsigned)number;
}

static void *allocate(size_t count, size_t width)
{
    void *memory = calloc(count, width);
    if (!memory)
        fail("not enough memory for inference");
    return memory;
}

static void load_vector(int fd, int fallback_fd, Tensor t, float *dst, WeightSum expected)
{
    _Alignas(4) uint16_t raw[A7_DIM];
    unsigned bytes = t.cols * sizeof(*raw);
    if (a7_read_checked(fd, raw, bytes, t.offset, expected) &&
        (fallback_fd < 0 || a7_read_checked(fallback_fd, raw, bytes, t.offset, expected)))
        fail("normalization or bias did not match its checksum");
    for (unsigned i = 0; i < t.cols; ++i) {
        dst[i] = a7_bf16(raw[i]);
        if (!isfinite(dst[i]))
            fail("model normalization or bias is non-finite");
    }
}

static WeightSum *open_checks(const char *path, uint64_t source_hash, int compact)
{
    const unsigned bytes = A7_CHECKS * sizeof(WeightSum);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        fail("a checksum index from a verified copy of the weights is required");
    }
    CheckHeader header;
    struct stat info;
    if (fstat(fd, &info) || info.st_size != (off_t)(sizeof(header) + bytes) ||
        a7_read(fd, &header, sizeof(header), 0) ||
        memcmp(header.magic, compact ? A7_COMPACT_CHECK_MAGIC : A7_CHECK_MAGIC, sizeof(header.magic)) ||
        header.source_header_hash != source_hash)
        fail("checksum index is invalid or belongs to a different model");
    WeightSum *checks = allocate(A7_CHECKS, sizeof(*checks));
    if (a7_read_checked(fd, checks, bytes, sizeof(header), header.table_sum))
        fail("cannot read a verified checksum index");
    close(fd);
    return checks;
}

static int read_model_header(int fd, ModelHeader *header, int require_complete)
{
    if (a7_read(fd, header, sizeof(*header), 0))
        fail("could not read the A7 weight header");
    int compact = !memcmp(header->magic, A7_COMPACT_MAGIC, sizeof(header->magic));
    if ((!compact && memcmp(header->magic, A7_MAGIC, sizeof(header->magic))) ||
        header->length != a7_stored_layout(compact).end)
        fail("invalid A7 Qwen Q4 model header");
    struct stat info;
    if (require_complete && (fstat(fd, &info) || (uint64_t)info.st_size != header->length))
        fail("incomplete A7 Qwen Q4 file");
    return compact;
}

static void initialize(Runner *r, int fd, int fallback_fd, const char *sum_path)
{
    ModelHeader header;
    if (!read_model_header(fd, &header, 1))
        fail("use a compact model as the primary input");
    int fallback_compact = 1;
    if (fallback_fd >= 0) {
        ModelHeader fallback_header;
        fallback_compact = read_model_header(fallback_fd, &fallback_header, 1);
        if (fallback_header.source_length != header.source_length ||
            fallback_header.source_header_hash != header.source_header_hash)
            fail("fallback weights belong to a different model");
    }
    r->layout = a7_stored_layout(1);
    r->spare = a7_stored_layout(fallback_compact);
    r->arena = placement(r->prompt);
    if (!r->arena.bytes) fail("prompt does not fit");
    /* Reader slots, emergency tile, row checks, descriptors, prompt IDs,
     * the runner and 2 MiB for stack + allocator must all fit the reserve. */
    size_t fixed = 3*TILE_SIZE + A7_CHECKS*sizeof(WeightSum) + sizeof(*r)
                 + MAX_TILES*sizeof(Tile) + r->prompt*sizeof(unsigned) + 2*MIB;
    if (fixed > FIXED) fail("fixed costs exceed the reserved space");
    r->estimated = r->arena.bytes + fixed;
    r->checks = open_checks(sum_path, header.source_header_hash, 1);
    Stream *s = &r->stream;
    a7_stream_init(s, fd, fallback_fd, 1, fallback_compact, TILE_SIZE, 1, r->checks);
    s->tiles = allocate(MAX_TILES,sizeof(Tile));
    for (unsigned i=0; i<2; ++i) s->slots[i].data = allocate(TILE_SIZE,1);
    s->cache = allocate(r->arena.bytes,1);
    view(&r->batch,r->prompt,s->cache+r->arena.body);
    a7_init_compact_q24(r->compact_q24);
    for (int i = 0; i < A7_HEAD / 2; ++i)
        r->invfreq[i] = powf(1000000.0f, -2.0f * i / A7_HEAD);

    unsigned check = 0;
    load_vector(fd, fallback_fd, r->layout.final_norm, r->final_norm, r->checks[check++]);
    for (int i = 0; i < A7_LAYERS; ++i) {
        Layer *l = &r->layers[i];
        const Tensor *t = r->layout.layer[i];
        load_vector(fd, fallback_fd, t[INPUT_NORM], l->input_norm, r->checks[check++]);
        load_vector(fd, fallback_fd, t[POST_NORM], l->post_norm, r->checks[check++]);
        load_vector(fd, fallback_fd, t[Q_BIAS], l->q_bias, r->checks[check++]);
        load_vector(fd, fallback_fd, t[K_BIAS], l->k_bias, r->checks[check++]);
        load_vector(fd, fallback_fd, t[V_BIAS], l->v_bias, r->checks[check++]);
    }
}

static void rmsnorm(float *out, const float *in, const float *weight)
{
    float square = 0.0f;
    for (unsigned i = 0; i < A7_DIM; ++i)
        square += in[i] * in[i];
    float scale = 1.0f / sqrtf(square * (1.0f / A7_DIM) + 1e-6f);
    for (unsigned i = 0; i < A7_DIM; ++i)
        out[i] = in[i] * scale * weight[i];
}

static void prepare(Batch *b, unsigned cols, float in[][cols], unsigned count)
{
    for (unsigned i = 0; i < count; ++i) {
        b->scales[i] = a7_quantize(b->quant[i], in[i], cols);
        if (!isfinite(b->scales[i]))
            fail("invalid activation before a matrix projection");
    }
}

static inline float dot(const Runner *r, const void *weight, unsigned t, unsigned groups)
{
    const Batch *b = &r->batch;
    return a7_dot_compact_row_fixed(weight, b->quant[t], groups, b->scales[t], r->compact_q24);
}

/* The UP projection has only one consumer. Multiplying it into the gate as
 * each row arrives avoids storing an entire second wide activation. */
enum Write { STORE, SWIGLU };

static inline void emit(enum Write how, unsigned rows, float out[][rows], unsigned t,
                        unsigned j, float value)
{
    if (how == STORE) {
        out[t][j] = value;
    } else {
        float gate = out[t][j];
        out[t][j] = gate/(1.0f+expf(-gate))*value;
    }
}

static void matvec(Runner *r, Range range, unsigned rows, float out[][rows],
                   unsigned cols, unsigned count, enum Write how)
{
    const unsigned groups = cols / A7_GROUP;
    for (unsigned i = range.first; i < range.end; ++i) {
        const Tile *tile = &r->stream.tiles[i];
        const CompactBlock *blocks = a7_stream_take(&r->stream, i);
        double start = a7_time();
        for (unsigned first=0; first<tile->rows; first+=4) {
            unsigned end = first+4 < tile->rows ? first+4 : tile->rows;
            unsigned t = 0;
#ifndef ONEPASS_SCALAR
            const Batch *b = &r->batch;
            for (; t+4<=count; t+=4) {
                for (unsigned row=first; row<end; ++row) {
                    float v[4];
                    dot4(v,blocks+row*groups,b->quant+t,groups,b->scales+t,r->compact_q24);
                    for (unsigned j=0; j<4; ++j)
                        emit(how,rows,out,t+j,tile->row+row,v[j]);
                }
            }
#endif
            for (; t<count; ++t) {
                for (unsigned row=first; row<end; ++row)
                    emit(how,rows,out,t,tile->row+row,dot(r,blocks+row*groups,t,groups));
            }
        }
        r->compute_seconds += a7_time() - start;
        a7_stream_release(&r->stream, i);
    }
}

static void rotary(float *head, const float *c, const float *s)
{
    for (unsigned j = 0; j < A7_HEAD / 2; ++j) {
        float lo = head[j], hi = head[j + A7_HEAD / 2];
        head[j] = lo * c[j] - hi * s[j];
        head[j + A7_HEAD / 2] = hi * c[j] + lo * s[j];
    }
}

static inline float *kv_row(Runner *r, unsigned layer, unsigned pos, unsigned value)
{
    /* Projections for the current causal prefix already occupy the Batch
       workspace. Apply the bias and rotation in place. Only old rows live in
       the pool while this layer's weights are still needed. */
    if (pos>=r->batch_start) {
        unsigned local=pos-r->batch_start;
        if (local>=r->batch.width) fail("invalid in-batch index");
        return value ? r->batch.v[local] : r->batch.k[local];
    }
    return history(r->stream.cache, r->arena, layer, pos, value);
}

static void attention(Runner *r, int layer, unsigned token, unsigned position)
{
    const Layer *l = &r->layers[layer];
    Batch *b = &r->batch;
    float *key = kv_row(r, layer, position, 0);
    float *value = kv_row(r, layer, position, 1);
    for (unsigned j = 0; j < A7_KV; ++j) {
        key[j] = b->k[token][j] + l->k_bias[j];
        value[j] = b->v[token][j] + l->v_bias[j];
    }
    for (unsigned head = 0; head < A7_KV_HEADS; ++head)
        rotary(key + head * A7_HEAD, b->cos[token], b->sin[token]);

    for (unsigned head = 0; head < A7_HEADS; ++head) {
        float *q = b->q[token] + head * A7_HEAD;
        float *out = b->att[token] + head * A7_HEAD;
        unsigned kv_offset = (head / (A7_HEADS / A7_KV_HEADS)) * A7_HEAD;
        for (unsigned j = 0; j < A7_HEAD; ++j)
            q[j] += l->q_bias[head * A7_HEAD + j];
        rotary(q, b->cos[token], b->sin[token]);

        float maximum = -INFINITY;
        for (unsigned p = 0; p <= position; ++p) {
            const float *k = kv_row(r, layer, p, 0) + kv_offset;
            float dot = 0.0f;
            for (unsigned j = 0; j < A7_HEAD; ++j)
                dot += q[j] * k[j];
            float score = dot * 0.125f;
            r->scores[p] = score;
            if (score > maximum)
                maximum = score;
        }
        float total = 0.0f;
        for (unsigned p = 0; p <= position; ++p) {
            r->scores[p] = expf(r->scores[p] - maximum);
            total += r->scores[p];
        }
        memset(out, 0, A7_HEAD * sizeof(float));
        float inverse = 1.0f / total;
        for (unsigned p = 0; p <= position; ++p) {
            const float *v = kv_row(r, layer, p, 1) + kv_offset;
            float fraction = r->scores[p] * inverse;
            for (unsigned j = 0; j < A7_HEAD; ++j)
                out[j] += fraction * v[j];
        }
    }
}

static void classify(Runner *r, unsigned last)
{
    Batch *b = &r->batch;
    rmsnorm(b->norm[last], b->x[last], r->final_norm);
    b->scales[last] = a7_quantize(b->quant[last], b->norm[last], A7_DIM);
    if (!isfinite(b->scales[last]))
        fail("invalid activation before the vocabulary projection");
    for (int i = 0; i < TOP; ++i)
        r->top[i] = (Candidate){-1, -INFINITY};

    const unsigned groups = A7_DIM / A7_GROUP;
    const unsigned stride = a7_stored_row_bytes(A7_DIM, r->stream.compact);
    r->logits_sum[0] = r->logits_sum[1] = 0;
    for (unsigned i = r->walk.head.first; i < r->walk.head.end; ++i) {
        const Tile *tile = &r->stream.tiles[i];
        const uint8_t *blocks = a7_stream_take(&r->stream, i);
        /* The caller has retired prompt scratch. The worker can still be
         * reading ahead in its own two slots; copy only after verification. */
        unsigned offset = tile->row * ROW;
        if (r->stream.first_fill && offset < r->arena.head) {
            if (tile->bytes != HEAD_TILE || offset+tile->bytes > r->arena.head)
                fail("classifier tile exceeds retired workspace");
            memcpy(r->stream.cache + r->arena.body + offset, blocks, tile->bytes);
        }
        double start = a7_time();
        for (unsigned row = 0; row < tile->rows; ++row) {
            float value = dot(r, blocks + (size_t)row * stride, last, groups);
            if (r->profile) {
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                r->logits_sum[0] += bits;
                r->logits_sum[1] += r->logits_sum[0];
            }
            if (value > r->top[TOP - 1].logit) {
                int at = TOP - 1;
                while (at && value > r->top[at - 1].logit) {
                    r->top[at] = r->top[at - 1];
                    --at;
                }
                r->top[at] = (Candidate){(int)(tile->row + row), value};
            }
        }
        r->compute_seconds += a7_time() - start;
        a7_stream_release(&r->stream, i);
    }
    if (r->top[0].id < 0 || !isfinite(r->top[0].logit) ||
        (r->top[0].logit == 0.0f && r->top[TOP - 1].logit == 0.0f))
        fail("model produced invalid logits");
}

static unsigned forward(Runner *r, const unsigned *token, unsigned position)
{
    Batch *b = &r->batch;
    Stream *s = &r->stream;
    unsigned count = b->width;
    const char *phase = position ? "decode" : "prefill";
    _Alignas(4) CompactBlock row[A7_DIM / A7_GROUP];
    double start = a7_time();
    r->compute_seconds = 0.0;
    r->batch_start = position;
    if (position+count > MAX_POSITIONS || count != (position ? 1u : r->prompt) ||
        build_walk(s,&r->walk,r->arena,&r->layout,&r->spare,position,r->prompt))
        fail("invalid forward layout");
    for (unsigned i = 0; i < count; ++i) {
        WeightSum expected = r->checks[A7_CHECKS - A7_VOCAB + token[i]];
        if (a7_stream_read_row(s, row, r->layout.embedding, r->spare.embedding,
                               token[i], expected))
            fail("input token embedding did not match its checksum");
        a7_unpack_compact_row(b->x[i], row, A7_DIM);
        int valid = 0;
        for (unsigned j = 0; j < A7_DIM; ++j) {
            float value = b->x[i][j];
            if (!isfinite(value))
                fail("input token embedding has a non-finite value");
            valid |= value != 0.0f;
        }
        if (!valid)
            fail("input token embedding is all zero");
        for (unsigned j = 0; j < A7_HEAD / 2; ++j) {
            float angle = (float)(position + i) * r->invfreq[j];
            b->cos[i][j] = cosf(angle);
            b->sin[i][j] = sinf(angle);
        }
    }

    a7_stream_start(s,r->walk.head.end);
    double last_layer = start;
    double at_layer[A7_LAYERS];
    for (int layer = 0; layer < A7_LAYERS; ++layer) {
        const Range *range = r->walk.matrix[layer];
        const Layer *l = &r->layers[layer];
        for (unsigned i = 0; i < count; ++i)
            rmsnorm(b->norm[i], b->x[i], l->input_norm);
        prepare(b, A7_DIM, b->norm, count);
        matvec(r, range[Q_WEIGHT], A7_DIM, b->q, A7_DIM, count, STORE);
        matvec(r, range[K_WEIGHT], A7_KV, b->k, A7_DIM, count, STORE);
        matvec(r, range[V_WEIGHT], A7_KV, b->v, A7_DIM, count, STORE);
        for (unsigned i = 0; i < count; ++i)
            attention(r, layer, i, position + i);
        prepare(b, A7_DIM, b->att, count);
        matvec(r, range[O_WEIGHT], A7_DIM, b->projected, A7_DIM, count, STORE);
        for (unsigned i = 0; i < count; ++i) {
            for (unsigned j = 0; j < A7_DIM; ++j)
                b->x[i][j] += b->projected[i][j];
            rmsnorm(b->norm[i], b->x[i], l->post_norm);
        }
        prepare(b, A7_DIM, b->norm, count);
        matvec(r, range[GATE_WEIGHT], A7_FFN, b->gate, A7_DIM, count, STORE);
        matvec(r, range[UP_WEIGHT], A7_FFN, b->gate, A7_DIM, count, SWIGLU);
        prepare(b, A7_FFN, b->gate, count);
        matvec(r, range[DOWN_WEIGHT], A7_DIM, b->projected, A7_FFN, count, STORE);
        for (unsigned i = 0; i < count; ++i)
            for (unsigned j = 0; j < A7_DIM; ++j)
                b->x[i][j] += b->projected[i][j];
        /* DOWN has been released, and the file worker can only move forward.
           The consumer is the sole owner of this layer's retiring weights.
           Copy before the next layer overwrites the Batch scratch arrays. */
        for (unsigned t=0; t<count; ++t) {
            memcpy(history(s->cache,r->arena,layer,position+t,0),b->k[t],sizeof b->k[t]);
            memcpy(history(s->cache,r->arena,layer,position+t,1),b->v[t],sizeof b->v[t]);
        }
        if (r->profile) {
            double now = a7_time();
            at_layer[layer] = now - last_layer;
            last_layer = now;
        }
        if (r->progress && (layer + 1) % 4 == 0)
            fprintf(stderr, "progress phase=%s pos=%u layer=%d/%d elapsed=%.2f\n",
                    phase, position, layer + 1, A7_LAYERS, a7_time() - start);
    }
    if (!position) to_decode(b,s->cache);
    classify(r,0);
    a7_stream_finish(s);
    unsigned n = position+count;
    unsigned hot = layer_hot(r->arena,n)*A7_LAYERS+r->arena.head;
    unsigned hits = position ? layer_hot(r->arena,position)*A7_LAYERS+r->arena.head : 0;
    if (s->cached_bytes != hits || s->streamed_bytes + s->cached_bytes != MATRIX_BYTES ||
        hot + n*A7_KV_BYTES > RESIDENT) fail("matrix accounting mismatch");
    const double elapsed = a7_time() - start;
    fprintf(stderr, "%s pos=%u input=%u elapsed=%.3f input_tok_s=%.5f "
            "read_mib=%.2f read_s=%.3f wait_s=%.3f matvec_s=%.3f retries=%u fallback_rows=%u reread_mib=%.2f\n",
            phase, position, count, elapsed, count / elapsed,
            (double)r->stream.streamed_bytes / MIB, r->stream.read_seconds,
            r->stream.wait_seconds, r->compute_seconds, r->stream.retries, r->stream.fallback_rows,
            (double)r->stream.reread_bytes / MIB);
    if (r->profile) {
        fprintf(stderr, "traffic pos=%u read_bytes=%" PRIu64 " hit_bytes=%" PRIu64
                " cached=%u kv_used=%u slack=%u check_s=%.4f advice_errors=%u"
                " vocab_s=%.4f logits=%08" PRIx32 "%08" PRIx32,
                position, s->streamed_bytes, s->cached_bytes, hot, n*A7_KV_BYTES,
                RESIDENT-hot-n*A7_KV_BYTES, s->check_seconds, s->advice_errors,
                start+elapsed-last_layer,r->logits_sum[0],r->logits_sum[1]);
        fprintf(stderr, "\nlayers_s pos=%u", position);
        for (unsigned i = 0; i < A7_LAYERS; ++i)
            fprintf(stderr, " %.4f", at_layer[i]);
        fputc('\n', stderr);
        a7_snapshot(phase, position);
    }
    return (unsigned)r->top[0].id;
}

static void usage(const char *name)
{
    fprintf(stderr,"usage: %s [--new G] [--profile] [--progress] [--cold]\n"
                   "       [--fallback FILE] [--sums FILE] COMPACT ID...\n"
                   "       %s --plan INPUTS OUTPUTS\n",name,name);
}

/* --plan does not open a model or allocate a batch. Output length only
 * determines how many decode steps to price, never how memory is divided. */
static void describe(unsigned prompt, unsigned generated)
{
    Arena a = placement(prompt);
    if (!a.bytes || prompt+generated-1>MAX_POSITIONS) fail("request exceeds 1024 positions");
    uint64_t reads = MATRIX_BYTES, gap = 0;
    for (unsigned i=1; i<generated; ++i) {
        unsigned n = prompt+i-1;
        unsigned hit = layer_hot(a,n)*A7_LAYERS + a.head;
        reads += MATRIX_BYTES - hit;
        gap += RESIDENT - n*A7_KV_BYTES - hit;
    }
    fprintf(stderr,"onepass prompt=%u outputs=%u body=%u head=%u slab=%u scratch=%u "
            "arena=%u reserve=%u planned=%" PRIu64 " gap=%" PRIu64 "\n",
            prompt,generated,a.body,a.head,a.slab,prompt*WORK_ROW,a.bytes,FIXED,reads,gap);
}

int main(int argc, char **argv)
{
    if (argc==4 && !strcmp(argv[1],"--plan")) {
        describe(argument(argv[2],1,MAX_POSITIONS),argument(argv[3],1,MAX_POSITIONS));
        return 0;
    }
    unsigned generate=1;
    int cold=0,profile=0,progress=0;
    const char *sum_path=NULL, *fallback_path=NULL;
    const struct option options[] = {
        {"new",required_argument,NULL,'n'}, {"profile",no_argument,NULL,'R'},
        {"progress",no_argument,NULL,'p'}, {"cold",no_argument,NULL,'C'},
        {"sums",required_argument,NULL,'S'}, {"fallback",required_argument,NULL,'F'},
        {"help",no_argument,NULL,'h'}, {NULL,0,NULL,0}
    };
    int opt;
    while ((opt=getopt_long(argc,argv,"",options,NULL)) != -1) {
        switch (opt) {
        case 'n': generate=argument(optarg,1,MAX_POSITIONS); break;
        case 'R': profile=1; break;
        case 'p': progress=1; break;
        case 'C': cold=1; break;
        case 'S': sum_path=optarg; break;
        case 'F': fallback_path=optarg; break;
        case 'h': usage(argv[0]); return 0;
        default: usage(argv[0]); return 2;
        }
    }
    if (argc-optind<2) { usage(argv[0]); return 2; }
    setvbuf(stdout,NULL,_IOLBF,0);
    unsigned prompt=(unsigned)(argc-optind-1);
    if (prompt+generate-1>MAX_POSITIONS) fail("request exceeds 1024 positions");
    if (profile) describe(prompt,generate);
    unsigned *tokens = allocate(prompt, sizeof(*tokens));
    const char *model_path = argv[optind++];
    char *default_sums = NULL;
    if (!sum_path) {
        const size_t size = strlen(model_path) + sizeof(".sums");
        default_sums = allocate(size, 1);
        snprintf(default_sums, size, "%s.sums", model_path);
        sum_path = default_sums;
    }
    for (unsigned i = 0; i < prompt; ++i)
        tokens[i] = argument(argv[optind++], 0, A7_VOCAB - 1);
    int fd = open(model_path, O_RDONLY);
    if (fd < 0) {
        perror(model_path);
        return EXIT_FAILURE;
    }
    int fallback_fd = -1;
    if (fallback_path) {
        fallback_fd = open(fallback_path, O_RDONLY);
        if (fallback_fd < 0) {
            perror(fallback_path);
            return EXIT_FAILURE;
        }
    }
    if (cold) {
        int sums = open(sum_path, O_RDONLY);
        if (sums < 0 || a7_discard(sums, 0, 0) || a7_discard(fd, 0, 0) ||
            (fallback_fd >= 0 && a7_discard(fallback_fd, 0, 0)))
            fail("cannot request a cold file cache");
        close(sums);
    }
    if (profile)
        a7_snapshot("start", 0);
    Runner *r = allocate(1, sizeof(*r));
    r->prompt=prompt;
    r->profile=profile;
    r->progress=progress;
    const double start = a7_time();
    initialize(r,fd,fallback_fd,sum_path);
    free(default_sums);
    if (profile) {
        fprintf(stderr,"ready estimate=%" PRIu64 " tile_kib=%u layout=whole-rows prefetch=double-buffer\n",
                r->estimated,TILE_SIZE/1024);
        a7_snapshot("ready",0);
    }
    unsigned token=forward(r,tokens,0);
    unsigned produced = 0;
    double first_token = a7_time();
    for (unsigned i = 0; i < generate; ++i) {
        if (i)
            token = forward(r, &token, prompt + i - 1);
        printf("TOKEN %u top", token);
        for (int j = 0; j < TOP; ++j)
            printf(" %d:%.4f", r->top[j].id, r->top[j].logit);
        putchar('\n');
        ++produced;
        if (token == A7_EOS || token == A7_IM_END)
            break;
    }

    struct rusage usage_info;
    if (!getrusage(RUSAGE_SELF, &usage_info)) {
        double rss_mib = (double)usage_info.ru_maxrss / 1024.0;
#ifdef __APPLE__
        rss_mib /= 1024.0;
#endif
        const double done = a7_time();
        fprintf(stderr, "done generated=%u total_s=%.3f first_token_s=%.3f decode_tok_s=%.5f peak_rss_mib=%.2f\n",
                produced, done - start, first_token - start,
                produced > 1 ? (produced - 1) / (done - first_token) : 0.0, rss_mib);
    }
    a7_stream_destroy(&r->stream);
    close(fd);
    if (fallback_fd >= 0) close(fallback_fd);
    free(r->checks);
    free(r);
    free(tokens);
    return 0;
}
