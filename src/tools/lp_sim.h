/*
 * lp_sim.h - a simulated model for the pager's white-box tests (#18, #20).
 *
 * Reads weights through the region the way llama.cpp's qwen2 graph does
 * (third_party/llama.cpp/src/models/qwen2.cpp): one row of token_embd, then
 * each layer's tensors in graph order, then output_norm and output. With n
 * threads, each tensor's pages are split between them (like ggml's threads)
 * and there's a barrier between tensors (ggml finishes one op before the
 * next). With a verify fd, each tensor's first and last byte is checked
 * against the file. With compute_ns_per_mib, thread 0 also sleeps that long
 * per MiB of each tensor, standing in for llama.cpp's compute (about
 * 73 us/MiB: 3.3 ms per ~45 MiB layer, #18), so prefetch has something to
 * overlap with.
 */
#ifndef LP_SIM_H
#define LP_SIM_H

#include "lp_internal.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define LP_SIM_MAX_THREADS 8

static const char *lp_sim_layer_order[] = {
    "attn_norm.weight", "attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias",
    "attn_v.weight", "attn_v.bias", "attn_output.weight", "ffn_norm.weight",
    "ffn_up.weight", "ffn_gate.weight", "ffn_down.weight",
};
#define LP_SIM_N_ORDER (sizeof lp_sim_layer_order / sizeof lp_sim_layer_order[0])

struct lp_sim {
    const char *base;
    const lp_tensor_t **seq;   /* tensors in the order one pass reads them */
    size_t n_seq;
    const lp_tensor_t *embd;
    pthread_barrier_t bar;
    int n_threads, n_passes, first_pass, verify_fd;
    uint64_t compute_ns_per_mib;
    atomic_ulong bad;          /* bytes that didn't match the file */
};

/* Read every page of t that thread k of n owns (page index % n == k), plus
 * the tensor's first and last byte (thread 0). */
static inline void lp_sim_touch(struct lp_sim *s, const lp_tensor_t *t, int k, int n) {
    volatile char sink;
    uint64_t first = t->off & ~(uint64_t)(LP_PAGE - 1);
    size_t idx = 0;
    for (uint64_t pg = first; pg < t->off + t->size; pg += LP_PAGE, idx++) {
        if ((int)(idx % (size_t)n) != k) continue;
        sink = s->base[pg < t->off ? t->off : pg];   /* stay inside the tensor */
    }
    if (k == 0) {
        char a = s->base[t->off], b = s->base[t->off + t->size - 1];
        if (s->verify_fd >= 0) {
            char fa, fb;
            if (pread(s->verify_fd, &fa, 1, (off_t)t->off) != 1 || fa != a) atomic_fetch_add(&s->bad, 1);
            if (pread(s->verify_fd, &fb, 1, (off_t)(t->off + t->size - 1)) != 1 || fb != b)
                atomic_fetch_add(&s->bad, 1);
        }
        if (s->compute_ns_per_mib) {
            uint64_t ns = (uint64_t)((double)t->size / 1048576.0 * (double)s->compute_ns_per_mib);
            struct timespec ts = { (time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull) };
            nanosleep(&ts, NULL);
        }
    }
    (void)sink;
}

struct lp_sim_worker { struct lp_sim *s; int k; };

static inline void *lp_sim_thread(void *arg) {
    struct lp_sim_worker *w = arg;
    struct lp_sim *s = w->s;
    for (int pass = s->first_pass; pass < s->first_pass + s->n_passes; pass++) {
        if (w->k == 0) {   /* get_rows: one row of token_embd, a different one each pass */
            volatile char c = s->base[s->embd->off + (uint64_t)(pass * 7919 + 13) % s->embd->size];
            (void)c;
        }
        pthread_barrier_wait(&s->bar);
        for (size_t i = 0; i < s->n_seq; i++) {
            lp_sim_touch(s, s->seq[i], w->k, s->n_threads);
            pthread_barrier_wait(&s->bar);
        }
    }
    return NULL;
}

/* Run n_passes forward passes with n_threads threads. Passes are numbered
 * from first_pass (that picks the token_embd row). Returns the number of
 * bytes that didn't match the file (0 if verify_fd < 0). */
static inline unsigned long lp_sim_run_ex(lp_pager_t *p, const char *base, int n_threads, int first_pass, int n_passes,
                                   int verify_fd, uint64_t compute_ns_per_mib) {
    struct lp_sim s = { .base = base, .n_threads = n_threads, .n_passes = n_passes, .first_pass = first_pass,
                        .verify_fd = verify_fd, .compute_ns_per_mib = compute_ns_per_mib };
    s.seq = malloc(((size_t)p->n_layers * LP_SIM_N_ORDER + 2) * sizeof *s.seq);
    char name[96];
    for (int L = 0; L < p->n_layers; L++)
        for (size_t j = 0; j < LP_SIM_N_ORDER; j++) {
            snprintf(name, sizeof name, "blk.%d.%s", L, lp_sim_layer_order[j]);
            const lp_tensor_t *t = lp_gguf_find(p->tensors, p->n_tensors, name);
            if (t) s.seq[s.n_seq++] = t;
        }
    s.seq[s.n_seq++] = lp_gguf_find(p->tensors, p->n_tensors, "output_norm.weight");
    s.seq[s.n_seq++] = lp_gguf_find(p->tensors, p->n_tensors, "output.weight");
    s.embd = lp_gguf_find(p->tensors, p->n_tensors, "token_embd.weight");
    pthread_barrier_init(&s.bar, NULL, (unsigned)n_threads);
    pthread_t th[LP_SIM_MAX_THREADS];
    struct lp_sim_worker w[LP_SIM_MAX_THREADS];
    for (int k = 0; k < n_threads; k++) {
        w[k] = (struct lp_sim_worker){ &s, k };
        pthread_create(&th[k], NULL, lp_sim_thread, &w[k]);
    }
    for (int k = 0; k < n_threads; k++) pthread_join(th[k], NULL);
    pthread_barrier_destroy(&s.bar);
    free(s.seq);
    return atomic_load(&s.bad);
}

static inline unsigned long lp_sim_run(lp_pager_t *p, const char *base, int n_threads, int first_pass, int n_passes,
                                int verify_fd) {
    return lp_sim_run_ex(p, base, n_threads, first_pass, n_passes, verify_fd, 0);
}

#endif
