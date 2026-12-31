#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include "kernel.h"
#include "stream.h"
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

enum { MAX_BATCH = 8, TOP = 5, MIB = 1024 * 1024 };

typedef struct {
    float input_norm[A7_DIM], post_norm[A7_DIM];
    float q_bias[A7_DIM], k_bias[A7_KV], v_bias[A7_KV];
} Layer;

typedef struct {
    float x[MAX_BATCH][A7_DIM], norm[MAX_BATCH][A7_DIM];
    float q[MAX_BATCH][A7_DIM], k[MAX_BATCH][A7_KV], v[MAX_BATCH][A7_KV];
    float att[MAX_BATCH][A7_DIM], projected[MAX_BATCH][A7_DIM];
    float gate[MAX_BATCH][A7_FFN], up[MAX_BATCH][A7_FFN];
    Activation quant[MAX_BATCH][A7_FFN / A7_GROUP];
    float scales[MAX_BATCH];
    float cos[MAX_BATCH][A7_HEAD / 2], sin[MAX_BATCH][A7_HEAD / 2];
} Batch;

typedef struct {
    int id;
    float logit;
} Candidate;

typedef struct {
    Layout layout;
    Tensor fallback_embedding;
    Layer layers[A7_LAYERS];
    float final_norm[A7_DIM], invfreq[A7_HEAD / 2];
    int compact_q24[A7_FIXED_MAXIMUM_COUNT];
    Range ranges[A7_LAYERS][FIELD_COUNT], classifier;
    Stream stream;
    Batch batch;
    unsigned context;
    int progress, float_dot, profile;
    uint64_t estimated;
    uint32_t logits_sum[2];
    WeightSum *checks;
    unsigned embedding_checks;
    float *keys, *values, *scores;
    double compute_seconds;
    Candidate top[TOP];
} Runner;

static void fail(const char *reason)
{
    fprintf(stderr, "a7-qwen: %s\n", reason);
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

static WeightSum *open_checks(const char *path, uint64_t source_hash, int compact, WeightSum *sum)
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
    *sum = header.table_sum;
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

static void initialize(Runner *r, int fd, int fallback_fd, const char *sum_path,
                       unsigned ctx, unsigned tile, unsigned budget, int async,
                       const Plan *plan, unsigned prompt)
{
    ModelHeader header;
    int compact = read_model_header(fd, &header, 1);
    int fallback_compact = compact;
    if (fallback_fd >= 0) {
        ModelHeader fallback_header;
        fallback_compact = read_model_header(fallback_fd, &fallback_header, 0);
        if (fallback_header.source_length != header.source_length ||
            fallback_header.source_header_hash != header.source_header_hash)
            fail("fallback weights belong to a different model");
    }
    r->layout = a7_stored_layout(compact);
    Layout fallback = a7_stored_layout(fallback_compact);
    r->fallback_embedding = fallback.embedding;

    size_t kv_elements = (size_t)ctx * A7_LAYERS * A7_KV;
    r->context = ctx;
    WeightSum table_sum;
    r->checks = open_checks(sum_path, header.source_header_hash, compact, &table_sum);
    a7_stream_init(&r->stream, fd, fallback_fd, compact, fallback_compact, tile, async, r->checks);
    for (int i = 0; i < A7_LAYERS; ++i)
        for (int field = Q_WEIGHT; field < FIELD_COUNT; ++field)
            r->ranges[i][field] = a7_stream_add(&r->stream, r->layout.layer[i][field],
                                                fallback.layer[i][field]);
    r->embedding_checks = r->stream.check_next;
    r->classifier = a7_stream_add(&r->stream, r->layout.embedding, fallback.embedding);
    if (r->stream.check_next != A7_CHECKS)
        fail("inconsistent matrix layout");

    /* Budget is for explicit allocations, not the OS page cache. Allow one
       recovery tile even for mmap plus a 2 MiB stack and allocator margin. */
    uint64_t weights_kv = plan->pool_bytes ? plan->pool_bytes :
                          plan->cache_limit + 2ull * kv_elements * sizeof(float);
    unsigned buffers = plan->policy == A7_MAP ? 1 : (async ? 3 : 2);
    r->estimated = weights_kv + (uint64_t)ctx * sizeof(float) + (uint64_t)buffers * tile +
                   A7_CHECKS * sizeof(WeightSum) + sizeof(*r) + 2u * MIB +
                   prompt * sizeof(unsigned) + r->stream.count *
                   (sizeof(Tile) + (plan->pool_bytes ? sizeof(unsigned) : 0));
    if (r->estimated > (uint64_t)budget * MIB) {
        fprintf(stderr, "requested %.2f MiB with a %u MiB budget\n", (double)r->estimated / MIB, budget);
        fail("lower --ctx, --pool-kib or --cache-mib, or raise --budget-mib");
    }
    if (compact)
        a7_init_compact_q24(r->compact_q24);
    if (!plan->pool_bytes) {
        r->keys = allocate(kv_elements, sizeof(*r->keys));
        r->values = allocate(kv_elements, sizeof(*r->values));
    }
    r->scores = allocate(ctx, sizeof(*r->scores));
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
    a7_stream_plan(&r->stream, plan, r->classifier.first, header.length,
                   header.source_header_hash, table_sum);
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

static void prepare(Batch *b, unsigned cols, float in[MAX_BATCH][cols], unsigned count)
{
    for (unsigned i = 0; i < count; ++i) {
        b->scales[i] = a7_quantize(b->quant[i], in[i], cols);
        if (!isfinite(b->scales[i]))
            fail("invalid activation before a matrix projection");
    }
}

static inline float dot(const Runner *r, const void *weight, unsigned token, unsigned groups)
{
    const Batch *b = &r->batch;
    if (r->stream.compact) {
        if (r->float_dot)
            return a7_dot_compact_row(weight, b->quant[token], groups);
        return a7_dot_compact_row_fixed(weight, b->quant[token], groups, b->scales[token],
                                        r->compact_q24);
    }
    if (r->float_dot)
        return a7_dot_row(weight, b->quant[token], groups);
    return a7_dot_row_fixed(weight, b->quant[token], groups, b->scales[token]);
}

static void matvec(Runner *r, Range range, unsigned rows, float out[MAX_BATCH][rows],
                   unsigned cols, unsigned count)
{
    const unsigned groups = cols / A7_GROUP;
    const unsigned stride = a7_stored_row_bytes(cols, r->stream.compact);
    for (unsigned i = range.first; i < range.end; ++i) {
        const Tile *tile = &r->stream.tiles[i];
        const uint8_t *blocks = a7_stream_take(&r->stream, i);
        double start = a7_time();
        for (unsigned row = 0; row < tile->rows; ++row) {
            const void *weight = blocks + (size_t)row * stride;
            for (unsigned t = 0; t < count; ++t)
                out[t][tile->row + row] = dot(r, weight, t, groups);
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
    if (r->stream.pool_bytes)
        return a7_pool_row(&r->stream, layer, pos, value);
    return (value ? r->values : r->keys) + ((size_t)layer * r->context + pos) * A7_KV;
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
    for (unsigned i = r->classifier.first; i < r->classifier.end; ++i) {
        const Tile *tile = &r->stream.tiles[i];
        const uint8_t *blocks = a7_stream_take(&r->stream, i);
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

static unsigned forward(Runner *r, const unsigned *token, unsigned position,
                        unsigned count, int logits, const char *phase)
{
    Batch *b = &r->batch;
    union {
        Q4Block original[A7_DIM / A7_GROUP];
        CompactBlock compact[A7_DIM / A7_GROUP];
    } row;
    double start = a7_time();
    r->compute_seconds = 0.0;
    if (r->stream.pool_bytes)
        a7_stream_reserve_kv(&r->stream, position + count);
    for (unsigned i = 0; i < count; ++i) {
        WeightSum expected = r->checks[r->embedding_checks + token[i]];
        if (a7_stream_read_row(&r->stream, &row, r->layout.embedding, r->fallback_embedding,
                               token[i], expected))
            fail("input token embedding did not match its checksum");
        if (r->stream.compact)
            a7_unpack_compact_row(b->x[i], row.compact, A7_DIM);
        else
            a7_unpack_row(b->x[i], row.original, A7_DIM);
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

    a7_stream_start(&r->stream, logits ? r->classifier.end : r->classifier.first);
    double last_layer = start;
    double at_layer[A7_LAYERS];
    for (int layer = 0; layer < A7_LAYERS; ++layer) {
        const Range *range = r->ranges[layer];
        const Layer *l = &r->layers[layer];
        for (unsigned i = 0; i < count; ++i)
            rmsnorm(b->norm[i], b->x[i], l->input_norm);
        prepare(b, A7_DIM, b->norm, count);
        matvec(r, range[Q_WEIGHT], A7_DIM, b->q, A7_DIM, count);
        matvec(r, range[K_WEIGHT], A7_KV, b->k, A7_DIM, count);
        matvec(r, range[V_WEIGHT], A7_KV, b->v, A7_DIM, count);
        for (unsigned i = 0; i < count; ++i)
            attention(r, layer, i, position + i);
        prepare(b, A7_DIM, b->att, count);
        matvec(r, range[O_WEIGHT], A7_DIM, b->projected, A7_DIM, count);
        for (unsigned i = 0; i < count; ++i) {
            for (unsigned j = 0; j < A7_DIM; ++j)
                b->x[i][j] += b->projected[i][j];
            rmsnorm(b->norm[i], b->x[i], l->post_norm);
        }
        prepare(b, A7_DIM, b->norm, count);
        matvec(r, range[GATE_WEIGHT], A7_FFN, b->gate, A7_DIM, count);
        matvec(r, range[UP_WEIGHT], A7_FFN, b->up, A7_DIM, count);
        for (unsigned i = 0; i < count; ++i)
            for (unsigned j = 0; j < A7_FFN; ++j) {
                float value = b->gate[i][j];
                b->gate[i][j] = value / (1.0f + expf(-value)) * b->up[i][j];
            }
        prepare(b, A7_FFN, b->gate, count);
        matvec(r, range[DOWN_WEIGHT], A7_DIM, b->projected, A7_FFN, count);
        for (unsigned i = 0; i < count; ++i)
            for (unsigned j = 0; j < A7_DIM; ++j)
                b->x[i][j] += b->projected[i][j];
        if (r->profile) {
            double now = a7_time();
            at_layer[layer] = now - last_layer;
            last_layer = now;
        }
        if (r->progress && (layer + 1) % 4 == 0)
            fprintf(stderr, "progress phase=%s pos=%u layer=%d/%d elapsed=%.2f\n",
                    phase, position, layer + 1, A7_LAYERS, a7_time() - start);
    }
    if (logits)
        classify(r, count - 1);
    a7_stream_finish(&r->stream);
    const double elapsed = a7_time() - start;
    fprintf(stderr, "%s pos=%u input=%u elapsed=%.3f input_tok_s=%.5f "
            "read_mib=%.2f read_s=%.3f wait_s=%.3f matvec_s=%.3f retries=%u fallback_rows=%u reread_mib=%.2f\n",
            phase, position, count, elapsed, count / elapsed,
            (double)r->stream.streamed_bytes / MIB, r->stream.read_seconds,
            r->stream.wait_seconds, r->compute_seconds, r->stream.retries, r->stream.fallback_rows,
            (double)r->stream.reread_bytes / MIB);
    if (r->profile) {
        Stream *s = &r->stream;
        fprintf(stderr, "traffic pos=%u read_bytes=%" PRIu64 " mapped_bytes=%" PRIu64
                " hit_bytes=%" PRIu64 " cached=%" PRIu64 " kv_used=%" PRIu64
                " kv_pool=%" PRIu64 " evicted=%u check_s=%.4f advice_errors=%u",
                position, s->streamed_bytes, s->mapped_bytes, s->cached_bytes, s->cache_payload,
                (uint64_t)(position + count) * A7_KV_BYTES, s->kv_bytes, s->evicted,
                s->check_seconds, s->advice_errors);
        if (logits)
            fprintf(stderr, " vocab_s=%.4f logits=%08" PRIx32 "%08" PRIx32,
                    start + elapsed - last_layer, r->logits_sum[0], r->logits_sum[1]);
        fprintf(stderr, "\nlayers_s pos=%u", position);
        for (unsigned i = 0; i < A7_LAYERS; ++i)
            fprintf(stderr, " %.4f", at_layer[i]);
        fputc('\n', stderr);
        a7_snapshot(phase, position);
    }
    return logits ? (unsigned)r->top[0].id : 0;
}

static void usage(const char *program)
{
    fprintf(stderr, "usage: %s [--new N] [--ctx N] [--batch 1..8] [--tile-kib N]\n"
            "       [--cache-mib N] [--budget-mib N] [--sums FILE] [--fallback MODEL]\n"
            "       [--policy B0..B6] [--fill eager|chunk|first] [--pool-kib N]\n"
            "       [--layout FILE | --make-layout FILE] [--cold] [--profile]\n"
            "       [--sync] [--float-dot]\n"
            "       [--progress] MODEL TOKEN...\n",
            program);
}

int main(int argc, char **argv)
{
    unsigned generate = 1, ctx = 128, batch = 4, cache = 32, tile = 256, budget = 80;
    int async = 1, progress = 0, float_dot = 0;
    Plan plan = {.policy = A7_LEGACY};
    int profile = 0;
    const char *label = "legacy";
    const char *fill = "eager";
    const char *sum_path = NULL;
    const char *fallback_path = NULL;
    static const struct option options[] = {
        {"new", required_argument, NULL, 'n'}, {"ctx", required_argument, NULL, 'c'},
        {"batch", required_argument, NULL, 'b'}, {"tile-kib", required_argument, NULL, 't'},
        {"cache-mib", required_argument, NULL, 'm'}, {"budget-mib", required_argument, NULL, 'B'},
        {"sync", no_argument, NULL, 's'}, {"progress", no_argument, NULL, 'p'},
        {"float-dot", no_argument, NULL, 'f'},
        {"sums", required_argument, NULL, 'S'},
        {"fallback", required_argument, NULL, 'F'},
        {"policy", required_argument, NULL, 'P'}, {"pool-kib", required_argument, NULL, 'K'},
        {"fill", required_argument, NULL, 'I'}, {"layout", required_argument, NULL, 'L'},
        {"make-layout", required_argument, NULL, 'W'}, {"profile", no_argument, NULL, 'R'},
        {"cold", no_argument, NULL, 'C'},
        {"help", no_argument, NULL, 'h'}, {0, 0, NULL, 0},
    };
    int option;
    while ((option = getopt_long(argc, argv, "+n:c:b:t:m:B:S:F:sfph", options, NULL)) != -1) {
        switch (option) {
        case 'n': generate = argument(optarg, 1, A7_CONTEXT); break;
        case 'c': ctx = argument(optarg, 1, A7_CONTEXT); break;
        case 'b': batch = argument(optarg, 1, MAX_BATCH); break;
        case 't': tile = argument(optarg, 16, 2048); break;
        case 'm': cache = argument(optarg, 0, 80); break;
        case 'B': budget = argument(optarg, 8, 96); break;
        case 'S': sum_path = optarg; break;
        case 'F': fallback_path = optarg; break;
        case 'P':
            if (strlen(optarg) != 2 || optarg[0] != 'B' || optarg[1] < '0' || optarg[1] > '6')
                fail("expected --policy B0 through B6");
            label = optarg;
            plan.policy = (enum Policy)(optarg[1] - '0');
            break;
        case 'I':
            fill = optarg;
            if (!strcmp(fill, "eager")) plan.fill = FILL_EAGER;
            else if (!strcmp(fill, "chunk")) plan.fill = FILL_CHUNK;
            else if (!strcmp(fill, "first")) plan.fill = FILL_FIRST;
            else fail("expected --fill eager, chunk or first");
            break;
        case 'W':
        case 'L':
            if (plan.layout)
                fail("specify only one layout path");
            plan.layout = optarg;
            plan.create = option == 'W';
            break;
        case 'R': profile = 1; break;
        case 'C': plan.cold = 1; break;
        case 'K': plan.pool_bytes = (uint64_t)argument(optarg, 1, 96 * 1024) * 1024; break;
        case 's': async = 0; break;
        case 'f': float_dot = 1; break;
        case 'p': progress = 1; break;
        case 'h': usage(argv[0]); return EXIT_SUCCESS;
        default: usage(argv[0]); return EXIT_FAILURE;
        }
    }
    if ((plan.policy == A7_PACKED) != (plan.layout != NULL))
        fail("B5 requires --layout FILE or --make-layout FILE, exclusively");
    if (plan.policy != A7_LEGACY) {
        if (!async)
            fail("--sync is a legacy switch, select B1 for synchronous reads");
        async = plan.policy >= A7_PREFETCH;
        if (plan.policy < A7_PREFIX)
            cache = 0;
    }
    if (plan.fill != FILL_EAGER && !cache)
        fail("--fill needs a positive cache");
    if (plan.fill == FILL_CHUNK && (plan.policy == A7_BALANCED || plan.policy == A7_SHARED))
        fail("--fill chunk is only for contiguous cache loads");
    if (plan.pool_bytes && plan.policy != A7_SHARED)
        fail("--pool-kib is only for B6");
    plan.cache_limit = (uint64_t)cache * MIB;
    if (argc - optind < (plan.create ? 1 : 2) || (plan.create && argc - optind != 1)) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    const unsigned prompt = (unsigned)(argc - optind - 1);
    if (prompt + generate - 1 > ctx)
        fail("prompt and generation would exceed --ctx");
    if (plan.policy == A7_SHARED) {
        if (!plan.pool_bytes)
            plan.pool_bytes = plan.cache_limit;
        if (a7_kv_capacity(prompt + generate - 1) > plan.pool_bytes)
            fail("KV would exceed B6 pool");
        uint64_t available = plan.pool_bytes - a7_kv_capacity(prompt < batch ? prompt : batch);
        if (plan.cache_limit > available)
            plan.cache_limit = available;
    }
    unsigned *tokens = allocate(prompt ? prompt : 1, sizeof(*tokens));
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
    if (plan.cold) {
        int sums = open(sum_path, O_RDONLY);
        if (sums < 0 || a7_discard(sums, 0, 0) || a7_discard(fd, 0, 0) ||
            (fallback_fd >= 0 && a7_discard(fallback_fd, 0, 0)))
            fail("cannot request a cold file cache");
        close(sums);
    }
    if (profile)
        a7_snapshot("start", 0);
    Runner *r = allocate(1, sizeof(*r));
    r->profile = profile;
    r->progress = progress;
    r->float_dot = float_dot;
    const double start = a7_time();
    initialize(r, fd, fallback_fd, sum_path, ctx, tile * 1024, budget, async, &plan, prompt);
    free(default_sums);
    if (plan.create)
        goto cleanup;
    fprintf(stderr, "ready init_s=%.3f cache_mib=%.2f tile_kib=%u tile_count=%u "
            "prefetch=%s dot=%s format=%s context=%u batch=%u budget_mib=%u\n",
            a7_time() - start, (double)r->stream.cache_length / MIB, tile, r->stream.count,
            async ? "double-buffer" : "synchronous", float_dot ? "float" : "fixed",
            r->stream.compact ? "compact36" : "original40", ctx, batch, budget);

    if (profile) {
        Stream *s = &r->stream;
        fprintf(stderr, "plan policy=%s fill=%s cold=%d cache_tiles=%u cache_payload=%" PRIu64
                " pool_bytes=%" PRIu64 " estimate=%" PRIu64 " preload_bytes=%" PRIu64
                " preload_s=%.4f runner=%zu tile_index=%zu table_bytes=%zu\n",
                label, fill, plan.cold, s->cache_count, s->cache_payload, s->pool_bytes,
                r->estimated, s->preload_bytes, s->preload_seconds, sizeof(*r),
                s->count * sizeof(Tile), A7_CHECKS * sizeof(WeightSum));
        a7_snapshot("ready", 0);
    }
    unsigned token = 0;
    for (unsigned i = 0; i < prompt; i += batch) {
        unsigned count = prompt - i < batch ? prompt - i : batch;
        token = forward(r, tokens + i, i, count, i + count == prompt, "prefill");
    }
    unsigned produced = 0;
    double first_token = a7_time();
    for (unsigned i = 0; i < generate; ++i) {
        if (i)
            token = forward(r, &token, prompt + i - 1, 1, 1, "decode");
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
cleanup:
    a7_stream_destroy(&r->stream);
    close(fd);
    if (fallback_fd >= 0)
        close(fallback_fd);
    free(r->scores);
    free(r->values);
    free(r->keys);
    free(r->checks);
    free(r);
    free(tokens);
    return EXIT_SUCCESS;
}
