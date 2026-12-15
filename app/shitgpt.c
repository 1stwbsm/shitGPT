#include "shitgpt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const float *ln1_w, *ln1_b, *qkv_w, *qkv_b, *proj_w, *proj_b;
    const float *ln2_w, *ln2_b, *fc_w, *fc_b, *fc2_w, *fc2_b;
} layer_t;

struct sg_model {
    sg_info info;
    float *weights; /* one block holding every tensor */
    const float *tok, *pos, *lnf_w, *lnf_b;
    layer_t *layers;
    /* scratch + KV cache */
    float *x, *h, *qkv, *att, *ff, *scores, *logits, *probs;
    float *kcache, *vcache; /* [n_layer][ctx][d] */
    int *idx;               /* sort buffer for top-k/top-p */
};

sg_params sg_default_params(void) {
    sg_params p = {0.9f, 50, 1.0f, 1.0f, 64, 400, -1, 1};
    return p;
}

sg_info sg_get_info(const sg_model *m) { return m->info; }

/* ---------- loading ---------- */

sg_model *sg_load(const char *path, char *err, size_t errlen) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "cannot open %s", path); return NULL; }

    char magic[4];
    uint32_t hdr[6];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "SGPT", 4) || fread(hdr, 4, 6, f) != 6) {
        snprintf(err, errlen, "not a shitGPT .bin file (bad header)");
        fclose(f); return NULL;
    }
    if (hdr[0] != 1) { snprintf(err, errlen, "unsupported file version %u", hdr[0]); fclose(f); return NULL; }

    sg_info in = {(int)hdr[1], (int)hdr[2], (int)hdr[3], (int)hdr[4], (int)hdr[5], 0};
    if (in.vocab != 257 || in.ctx < 1 || in.n_layer < 1 || in.n_head < 1 || in.d < 1 ||
        in.d % in.n_head || in.d > 16384 || in.ctx > 65536 || in.n_layer > 256) {
        snprintf(err, errlen, "implausible model shape (vocab %d ctx %d layers %d heads %d d %d)",
                 in.vocab, in.ctx, in.n_layer, in.n_head, in.d);
        fclose(f); return NULL;
    }

    long d = in.d;
    long per_layer = 2 * d + 3 * d * d + 3 * d + d * d + d + 2 * d + 4 * d * d + 4 * d + 4 * d * d + d;
    long total = (long)in.vocab * d + (long)in.ctx * d + in.n_layer * per_layer + 2 * d;
    in.n_params = total;

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    long expect = 28 + total * 4;
    if (fsize != expect) {
        snprintf(err, errlen, "file is %ld bytes, expected %ld for this shape (truncated or wrong format?)", fsize, expect);
        fclose(f); return NULL;
    }
    fseek(f, 28, SEEK_SET);

    sg_model *m = calloc(1, sizeof *m);
    m->info = in;
    m->weights = malloc(total * sizeof(float));
    if (!m->weights || fread(m->weights, sizeof(float), total, f) != (size_t)total) {
        snprintf(err, errlen, "failed to read weights");
        fclose(f); sg_free(m); return NULL;
    }
    fclose(f);

    const float *w = m->weights;
#define TAKE(n) (w += (n), w - (n))
    m->tok = TAKE((long)in.vocab * d);
    m->pos = TAKE((long)in.ctx * d);
    m->layers = calloc(in.n_layer, sizeof(layer_t));
    for (int l = 0; l < in.n_layer; l++) {
        layer_t *L = &m->layers[l];
        L->ln1_w = TAKE(d);  L->ln1_b = TAKE(d);
        L->qkv_w = TAKE(3 * d * d); L->qkv_b = TAKE(3 * d);
        L->proj_w = TAKE(d * d); L->proj_b = TAKE(d);
        L->ln2_w = TAKE(d);  L->ln2_b = TAKE(d);
        L->fc_w = TAKE(4 * d * d); L->fc_b = TAKE(4 * d);
        L->fc2_w = TAKE(4 * d * d); L->fc2_b = TAKE(d);
    }
    m->lnf_w = TAKE(d);
    m->lnf_b = TAKE(d);
#undef TAKE

    m->x = malloc(d * sizeof(float));
    m->h = malloc(d * sizeof(float));
    m->qkv = malloc(3 * d * sizeof(float));
    m->att = malloc(d * sizeof(float));
    m->ff = malloc(4 * d * sizeof(float));
    m->scores = malloc(in.ctx * sizeof(float));
    m->logits = malloc(in.vocab * sizeof(float));
    m->probs = malloc(in.vocab * sizeof(float));
    m->idx = malloc(in.vocab * sizeof(int));
    size_t cache = (size_t)in.n_layer * in.ctx * d;
    m->kcache = malloc(cache * sizeof(float));
    m->vcache = malloc(cache * sizeof(float));
    if (!m->kcache || !m->vcache) { snprintf(err, errlen, "out of memory"); sg_free(m); return NULL; }
    return m;
}

void sg_free(sg_model *m) {
    if (!m) return;
    free(m->weights); free(m->layers);
    free(m->x); free(m->h); free(m->qkv); free(m->att); free(m->ff);
    free(m->scores); free(m->logits); free(m->probs); free(m->idx);
    free(m->kcache); free(m->vcache);
    free(m);
}

/* ---------- forward pass ---------- */

static void layernorm(float *out, const float *x, const float *w, const float *b, int n) {
    float mean = 0, var = 0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
    float inv = 1.0f / sqrtf(var / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

/* out[o] = b[o] + sum_i W[o][i] * x[i]   (W row-major [n_out][n_in], PyTorch layout) */
static void linear(float *out, const float *x, const float *W, const float *b, int n_in, int n_out) {
    for (int o = 0; o < n_out; o++) {
        const float *row = W + (long)o * n_in;
        float s = b ? b[o] : 0.0f;
        for (int i = 0; i < n_in; i++) s += row[i] * x[i];
        out[o] = s;
    }
}

static float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

/* Runs one token at position pos (0-based, < ctx), fills m->logits. */
static void forward(sg_model *m, int token, int pos) {
    const int d = m->info.d, nh = m->info.n_head, hd = d / nh, ctx = m->info.ctx;
    float *x = m->x;
    for (int i = 0; i < d; i++) x[i] = m->tok[(long)token * d + i] + m->pos[(long)pos * d + i];

    for (int l = 0; l < m->info.n_layer; l++) {
        const layer_t *L = &m->layers[l];
        float *kc = m->kcache + (size_t)l * ctx * d, *vc = m->vcache + (size_t)l * ctx * d;

        layernorm(m->h, x, L->ln1_w, L->ln1_b, d);
        linear(m->qkv, m->h, L->qkv_w, L->qkv_b, d, 3 * d);
        memcpy(kc + (size_t)pos * d, m->qkv + d, d * sizeof(float));
        memcpy(vc + (size_t)pos * d, m->qkv + 2 * d, d * sizeof(float));

        const float scale = 1.0f / sqrtf((float)hd);
        for (int hh = 0; hh < nh; hh++) {
            const float *q = m->qkv + hh * hd;
            float mx = -INFINITY;
            for (int t = 0; t <= pos; t++) {
                const float *k = kc + (size_t)t * d + hh * hd;
                float s = 0;
                for (int i = 0; i < hd; i++) s += q[i] * k[i];
                s *= scale;
                m->scores[t] = s;
                if (s > mx) mx = s;
            }
            float sum = 0;
            for (int t = 0; t <= pos; t++) sum += (m->scores[t] = expf(m->scores[t] - mx));
            float *o = m->att + hh * hd;
            memset(o, 0, hd * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const float *v = vc + (size_t)t * d + hh * hd;
                float a = m->scores[t] / sum;
                for (int i = 0; i < hd; i++) o[i] += a * v[i];
            }
        }
        linear(m->h, m->att, L->proj_w, L->proj_b, d, d);
        for (int i = 0; i < d; i++) x[i] += m->h[i];

        layernorm(m->h, x, L->ln2_w, L->ln2_b, d);
        linear(m->ff, m->h, L->fc_w, L->fc_b, d, 4 * d);
        for (int i = 0; i < 4 * d; i++) m->ff[i] = gelu(m->ff[i]);
        linear(m->h, m->ff, L->fc2_w, L->fc2_b, 4 * d, d);
        for (int i = 0; i < d; i++) x[i] += m->h[i];
    }
    layernorm(m->h, x, m->lnf_w, m->lnf_b, d);
    linear(m->logits, m->h, m->tok, NULL, d, m->info.vocab); /* tied head */
}

/* ---------- sampling ---------- */

static uint64_t rng_next(uint64_t *s) { /* xorshift64* */
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return *s * 0x2545F4914F6CDD1DULL;
}
static float rng_float(uint64_t *s) { return (rng_next(s) >> 40) / 16777216.0f; }

static const float *g_sort_probs;
static int cmp_desc(const void *a, const void *b) {
    float pa = g_sort_probs[*(const int *)a], pb = g_sort_probs[*(const int *)b];
    return (pa < pb) - (pa > pb);
}

static int sample(sg_model *m, const sg_params *p, const int *hist, int nhist, uint64_t *rng) {
    const int V = m->info.vocab;
    float *lg = m->logits, *pr = m->probs;
    if (!p->stop_at_eot) lg[SG_EOT] = -INFINITY; /* never end on its own */

    if (p->repeat_penalty != 1.0f) {
        int start = nhist - p->repeat_window; if (start < 0) start = 0;
        for (int i = start; i < nhist; i++) {
            int t = hist[i];
            if (t == SG_EOT) continue;
            lg[t] = lg[t] > 0 ? lg[t] / p->repeat_penalty : lg[t] * p->repeat_penalty;
        }
    }

    int best = 0;
    for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
    if (p->temperature <= 0.0f) return best;

    float mx = lg[best], sum = 0;
    for (int i = 0; i < V; i++) sum += (pr[i] = expf((lg[i] - mx) / p->temperature));
    for (int i = 0; i < V; i++) { pr[i] /= sum; m->idx[i] = i; }

    g_sort_probs = pr;
    qsort(m->idx, V, sizeof(int), cmp_desc);
    int n = V;
    if (p->top_k > 0 && p->top_k < n) n = p->top_k;
    if (p->top_p < 1.0f) {
        float c = 0;
        for (int i = 0; i < n; i++) { c += pr[m->idx[i]]; if (c >= p->top_p) { n = i + 1; break; } }
    }
    float kept = 0;
    for (int i = 0; i < n; i++) kept += pr[m->idx[i]];
    float r = rng_float(rng) * kept;
    for (int i = 0; i < n; i++) { r -= pr[m->idx[i]]; if (r <= 0) return m->idx[i]; }
    return m->idx[n - 1];
}

/* ---------- generation ---------- */

int sg_generate(sg_model *m, const char *prompt, size_t prompt_len,
                const sg_params *p, sg_byte_cb cb, void *user) {
    const int ctx = m->info.ctx;
    int cap = (int)prompt_len + p->max_tokens + 2;
    int *hist = malloc(cap * sizeof(int));
    int n = 0;
    if (prompt_len == 0) hist[n++] = SG_EOT; /* nothing to continue: start as if at a new document */
    for (size_t i = 0; i < prompt_len; i++) hist[n++] = (unsigned char)prompt[i];

    uint64_t rng = p->seed >= 0 ? (uint64_t)p->seed : (uint64_t)time(NULL) ^ (uint64_t)clock() << 20;
    rng = rng * 0x9E3779B97F4A7C15ULL + 1; /* never zero */

    /* Window of the last <= ctx tokens currently in the KV cache. Positions are
     * absolute embeddings, so when it fills we slide by half and re-run it. */
    int win_start = n > ctx ? n - ctx : 0;
    for (int i = win_start; i < n; i++) forward(m, hist[i], i - win_start);

    int produced = 0;
    while (produced < p->max_tokens) {
        int t = sample(m, p, hist, n, &rng);
        if (t == SG_EOT) break;
        hist[n++] = t;
        produced++;
        if (cb && cb((unsigned char)t, user)) break;
        if (produced >= p->max_tokens) break;

        if (n - win_start > ctx) {
            win_start = n - ctx / 2;
            for (int i = win_start; i < n; i++) forward(m, hist[i], i - win_start);
        } else {
            forward(m, t, n - 1 - win_start);
        }
    }
    free(hist);
    return produced;
}
