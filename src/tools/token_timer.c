/*
 * token_timer.c - per-token latency for llama.cpp (#9), as an LD_PRELOAD shim.
 *
 * Built into build/libtoken_timer.so. It times every forward pass llama.cpp
 * runs, with no change to llama.cpp, and writes one CSV row per pass at exit.
 * A generated token is one pass, so each "gen" row is one token.
 *
 * In this llama.cpp version every forward pass goes through llama_process()
 * in libllama.so, called through the dynamic linker from libllama-common and
 * the tool, so the shim can wrap it (the same way the pager and madvise
 * shims wrap mmap). The batch is opaque, so the shim counts the tokens added
 * to each batch by wrapping llama_batch_ext_init/clear/add/add_token/add_embd.
 * A pass is labelled the way llama.cpp's own timing lines count it
 * (llama-context.cpp: 1 token = "eval", more = "prompt eval"):
 *   warmup  passes before the llama_perf_context_reset() that ends warmup
 *   prompt  more than one token
 *   gen     exactly one token: one generated token
 *
 * The timer is CLOCK_MONOTONIC around the llama_process() call. The CPU
 * backend computes synchronously, so this is the whole forward pass,
 * including every page fault it takes (mmap, madvise or LayerPager).
 *
 * Environment:
 *   TT_CSV   file to write (e.g. results/raw/.../tokens.csv). Unset = do nothing.
 *
 * CSV columns:
 *   pass        0, 1, 2, ... in order
 *   kind        warmup | prompt | gen
 *   n_tokens    tokens in the batch
 *   start_ms    pass start, ms after the first pass started
 *   latency_ms  how long llama_process() took
 *   gap_ms      time since the previous pass ended (sampling, printing; empty for pass 0)
 *
 * Usage (with other shims too: LD_PRELOAD takes a space-separated list):
 *   LD_PRELOAD=$PWD/build/libtoken_timer.so TT_CSV=results/raw/tokens.csv \
 *     third_party/llama.cpp/build/bin/llama-completion ...
 *   scripts/analysis/token_stats.py results/raw/tokens.csv
 */
#define _GNU_SOURCE
#include "llama.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_PASSES 65536
#define MAX_BATCHES 64

enum { K_WARMUP, K_PROMPT, K_GEN };
static const char *const kind_name[] = {"warmup", "prompt", "gen"};

typedef struct {
    double start_ms, end_ms;
    int n_tokens;
    unsigned char kind;
} pass_t;

static int32_t (*real_process)(struct llama_context *, enum llama_process_type, struct llama_batch_ext *);
static struct llama_batch_ext *(*real_init)(struct llama_context *);
static void (*real_free)(struct llama_batch_ext *);
static void (*real_clear)(struct llama_batch_ext *);
static int32_t (*real_add)(struct llama_batch_ext *, llama_seq_id);
static int32_t (*real_add_token)(struct llama_batch_ext *, llama_seq_id, llama_token);
static int32_t (*real_add_embd)(struct llama_batch_ext *, llama_seq_id, struct llama_embd);
static void (*real_perf_reset)(struct llama_context *);

static const char *csv_path;
static pass_t *passes;
static size_t n_passes, n_dropped;
static double t0 = -1;

/* Token count per live batch. llama.cpp keeps only a few batches at a time. */
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct { struct llama_batch_ext *b; int n; } batches[MAX_BATCHES];

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void *must_sym(const char *name) {
    void *p = dlsym(RTLD_NEXT, name);
    if (!p) {
        fprintf(stderr, "token_timer: %s not found: %s\n", name, dlerror());
        abort();
    }
    return p;
}

static void init_syms(void) {
    real_process = must_sym("llama_process");
    real_init = must_sym("llama_batch_ext_init");
    real_free = must_sym("llama_batch_ext_free");
    real_clear = must_sym("llama_batch_ext_clear");
    real_add = must_sym("llama_batch_ext_add");
    real_add_token = must_sym("llama_batch_ext_add_token");
    real_add_embd = must_sym("llama_batch_ext_add_embd");
    real_perf_reset = must_sym("llama_perf_context_reset");
}

/* dlsym on first use, once. */
static void resolve(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, init_syms);
}

__attribute__((constructor)) static void tt_init(void) {
    csv_path = getenv("TT_CSV");
    if (!csv_path || !*csv_path) {
        csv_path = NULL;
        return;
    }
    passes = malloc(MAX_PASSES * sizeof *passes);
    if (!passes) {
        fprintf(stderr, "token_timer: out of memory; not timing\n");
        csv_path = NULL;
    }
}

__attribute__((destructor)) static void tt_fini(void) {
    if (!csv_path) return;
    FILE *f = fopen(csv_path, "w");
    if (!f) {
        fprintf(stderr, "token_timer: can't write TT_CSV=%s: %m\n", csv_path);
        return;
    }
    fprintf(f, "pass,kind,n_tokens,start_ms,latency_ms,gap_ms\n");
    size_t n_gen = 0;
    double gen_ms = 0;
    for (size_t i = 0; i < n_passes; i++) {
        const pass_t *p = &passes[i];
        fprintf(f, "%zu,%s,%d,%.3f,%.3f,", i, kind_name[p->kind], p->n_tokens, p->start_ms - t0,
                p->end_ms - p->start_ms);
        if (i > 0) fprintf(f, "%.3f", p->start_ms - passes[i - 1].end_ms);
        fputc('\n', f);
        if (p->kind == K_GEN) {
            n_gen++;
            gen_ms += p->end_ms - p->start_ms;
        }
    }
    fclose(f);
    fprintf(stderr, "token_timer: %zu passes (%zu gen, %.2f tokens/s)%s -> %s\n", n_passes, n_gen,
            gen_ms > 0 ? n_gen * 1e3 / gen_ms : 0.0, n_dropped ? " SOME DROPPED" : "", csv_path);
}

/* ---- batch token counting ---- */

static int *slot(struct llama_batch_ext *b, int create) {
    for (int i = 0; i < MAX_BATCHES; i++)
        if (batches[i].b == b) return &batches[i].n;
    if (!create) return NULL;
    for (int i = 0; i < MAX_BATCHES; i++)
        if (!batches[i].b) {
            batches[i].b = b;
            batches[i].n = 0;
            return &batches[i].n;
        }
    return NULL;
}

/* add* return the new entry's index (>= 0), so the size is index + 1. */
static int32_t note_add(struct llama_batch_ext *b, int32_t idx) {
    if (csv_path && idx >= 0) {
        pthread_mutex_lock(&mu);
        int *n = slot(b, 1);
        if (n && idx + 1 > *n) *n = idx + 1;
        pthread_mutex_unlock(&mu);
    }
    return idx;
}

struct llama_batch_ext *llama_batch_ext_init(struct llama_context *ctx) {
    resolve();
    struct llama_batch_ext *b = real_init(ctx);
    if (csv_path && b) {
        pthread_mutex_lock(&mu);
        int *n = slot(b, 1);
        if (n) *n = 0;
        pthread_mutex_unlock(&mu);
    }
    return b;
}

void llama_batch_ext_free(struct llama_batch_ext *b) {
    resolve();
    if (csv_path) {
        pthread_mutex_lock(&mu);
        for (int i = 0; i < MAX_BATCHES; i++)
            if (batches[i].b == b) batches[i].b = NULL;
        pthread_mutex_unlock(&mu);
    }
    real_free(b);
}

void llama_batch_ext_clear(struct llama_batch_ext *b) {
    resolve();
    if (csv_path) {
        pthread_mutex_lock(&mu);
        int *n = slot(b, 0);
        if (n) *n = 0;
        pthread_mutex_unlock(&mu);
    }
    real_clear(b);
}

int32_t llama_batch_ext_add(struct llama_batch_ext *b, llama_seq_id seq) {
    resolve();
    return note_add(b, real_add(b, seq));
}

int32_t llama_batch_ext_add_token(struct llama_batch_ext *b, llama_seq_id seq, llama_token id) {
    resolve();
    return note_add(b, real_add_token(b, seq, id));
}

int32_t llama_batch_ext_add_embd(struct llama_batch_ext *b, llama_seq_id seq, struct llama_embd embd) {
    resolve();
    return note_add(b, real_add_embd(b, seq, embd));
}

/* ---- timing ---- */

void llama_perf_context_reset(struct llama_context *ctx) {
    resolve();
    /* llama.cpp resets its counters right after the warmup pass; so do we. */
    if (csv_path)
        for (size_t i = 0; i < n_passes; i++) passes[i].kind = K_WARMUP;
    real_perf_reset(ctx);
}

int32_t llama_process(struct llama_context *ctx, enum llama_process_type type, struct llama_batch_ext *b) {
    resolve();
    if (!csv_path || type != LLAMA_PROCESS_TYPE_DECODE) return real_process(ctx, type, b);

    pthread_mutex_lock(&mu);
    int *np = slot(b, 0);
    int n = np ? *np : -1;
    pthread_mutex_unlock(&mu);

    double start = now_ms();
    int32_t rc = real_process(ctx, type, b);
    double end = now_ms();

    if (t0 < 0) t0 = start;
    if (n_passes < MAX_PASSES)
        passes[n_passes++] = (pass_t){start, end, n, n == 1 ? K_GEN : K_PROMPT};
    else
        n_dropped++;
    return rc;
}
