/*
 * lp_layer_test.c - tests for layer tracking with tripwire pages (#18).
 *
 *   1. The C GGUF reader agrees with scripts/analysis/gguf_layers.py: every
 *      tensor's name, layer, offset and size match results/tensor_map_*.csv.
 *   2. Tripwire placement: every unit (each layer, plus the output tensors)
 *      has a tripwire page that lies wholly inside its first weight and
 *      overlaps no other tensor.
 *   3. Reading a layer's neighbour in the file doesn't trip it: all of
 *      blk.0.attn_v.weight (which shares a page with blk.1.attn_norm) records
 *      no entry and leaves layer 1's tripwire unfilled.
 *   4. A simulated model reads one token_embd row, then every layer's tensors
 *      in llama.cpp's qwen2 graph order, then output_norm and output. Over 3
 *      passes the log must be exactly 3 x (0, 1, ..., 36) with rising times.
 *      Run single-threaded, with 4 threads splitting each tensor's pages
 *      (like ggml's threads, with a barrier between ops), and with 4 threads
 *      under a 256 MiB budget (FIFO eviction drops tripwire pages too).
 *   5. With no_tripwires there are no entries.
 *
 * Usage: ./build/lp_layer_test <model.gguf> <tensor_map.csv>
 */
#define _GNU_SOURCE
#include "lp_internal.h"
#include "lp_sim.h"

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define THREADS 4
#define PASSES 3

static unsigned long failures;
#define CHECK(cond, ...) do { \
        if (cond) { printf("[ok] "); } else { printf("[fail] "); failures++; } \
        printf(__VA_ARGS__); printf("\n"); \
    } while (0)

static void on_alarm(int sig) {
    (void)sig;
    static const char msg[] = "[fail] timed out: a fault was never resolved\n";
    ssize_t w = write(STDOUT_FILENO, msg, sizeof msg - 1);
    (void)w;
    _exit(1);
}

/* The simulated model lives in lp_sim.h (shared with lp_evict_test). */
static void run_sim(lp_pager_t *p, const char *base, int n_threads) {
    lp_sim_run(p, base, n_threads, 0, PASSES, -1);
}

static void touch_tensor(const char *base, const lp_tensor_t *t, int k, int n) {
    struct lp_sim s = { .base = base, .verify_fd = -1 };
    lp_sim_touch(&s, t, k, n);
}

/* Is the log exactly PASSES x (0 .. n_units-1), with times that never go back? */
static int log_ok(lp_pager_t *p, char *why, size_t whylen) {
    lp_layer_event_t *ev = malloc(LP_LOG_MAX * sizeof *ev);
    size_t n = lp_layer_log(p, ev, LP_LOG_MAX);
    int ok = 1;
    if (n != (size_t)PASSES * (size_t)p->n_units) {
        snprintf(why, whylen, "%zu entries, expected %d", n, PASSES * p->n_units);
        ok = 0;
    }
    for (size_t i = 0; ok && i < n; i++) {
        if (ev[i].unit != (int)(i % (size_t)p->n_units)) {
            snprintf(why, whylen, "entry %zu is unit %d, expected %d", i, ev[i].unit, (int)(i % (size_t)p->n_units));
            ok = 0;
        } else if (i && ev[i].t_ns < ev[i - 1].t_ns) {
            snprintf(why, whylen, "time went backwards at entry %zu", i);
            ok = 0;
        }
    }
    free(ev);
    return ok;
}

static lp_pager_t *open_with(const char *model, const lp_config_t *cfg, char **base) {
    void *b;
    size_t len;
    lp_pager_t *p = lp_open(model, NULL, 0, cfg, &b, &len);
    if (!p) { printf("[fail] lp_open: %s\n", strerror(errno)); exit(1); }
    *base = b;
    return p;
}

static int resident_page(const char *base, uint64_t off) {
    unsigned char v = 0;
    return mincore((void *)(base + off), LP_PAGE, &v) == 0 && (v & 1);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <model.gguf> <tensor_map.csv>\n", argv[0]); return 2; }
    const char *model = argv[1];
    signal(SIGALRM, on_alarm);
    alarm(300);

    /* 1. The C reader against the Python script's CSV. */
    lp_tensor_t *t;
    size_t nt;
    int n_layers;
    int rc = lp_gguf_read(model, &t, &nt, &n_layers);
    if (rc) { printf("[fail] lp_gguf_read: %s\n", strerror(-rc)); return 1; }
    FILE *csv = fopen(argv[2], "r");
    if (!csv) { perror(argv[2]); return 2; }
    char line[512];
    size_t rows = 0, same = 0;
    if (!fgets(line, sizeof line, csv)) return 2;   /* header */
    while (fgets(line, sizeof line, csv)) {
        int layer;
        char unit[64], name[128], type[32];
        unsigned long long start, end, bytes;
        if (sscanf(line, "%d,%63[^,],%127[^,],%31[^,],%llu,%llu,%llu", &layer, unit, name, type, &start, &end, &bytes) != 7)
            continue;
        if (rows < nt && strcmp(t[rows].name, name) == 0 && t[rows].layer == layer && t[rows].off == start &&
            t[rows].size == bytes)
            same++;
        rows++;
    }
    fclose(csv);
    CHECK(rows == nt && same == nt && n_layers == 36,
          "C GGUF reader matches gguf_layers.py: %zu of %zu tensors identical (name, layer, offset, size), %d layers",
          same, nt, n_layers);
    lp_gguf_free(t, nt);

    /* 2. Tripwire placement. */
    lp_config_t cfg = { 0 };
    char *base;
    lp_pager_t *p = open_with(model, &cfg, &base);
    int placed = 0, inside = 0, alone = 0;
    for (int u = 0; u < p->n_units; u++) {
        uint64_t pg = p->trip_off[u];
        if (pg == UINT64_MAX) continue;
        placed++;
        char name[64];
        if (u < p->n_layers) snprintf(name, sizeof name, "blk.%d.attn_norm.weight", u);
        else snprintf(name, sizeof name, "output_norm.weight");
        const lp_tensor_t *own = lp_gguf_find(p->tensors, p->n_tensors, name);
        inside += own && pg >= own->off && pg + LP_PAGE <= own->off + own->size;
        int others = 0;
        for (size_t i = 0; i < p->n_tensors; i++)
            others += &p->tensors[i] != own && p->tensors[i].off < pg + LP_PAGE && p->tensors[i].off + p->tensors[i].size > pg;
        alone += others == 0;
    }
    CHECK(placed == p->n_units && inside == placed && alone == placed,
          "%d of %d units have a tripwire; all lie wholly inside their first weight and overlap no other tensor",
          placed, p->n_units);

    /* 3. Reading layer 0's last tensor in the file (next to layer 1's tripwire) trips nothing. */
    const lp_tensor_t *v0 = lp_gguf_find(p->tensors, p->n_tensors, "blk.0.attn_v.weight");
    const lp_tensor_t *n1 = lp_gguf_find(p->tensors, p->n_tensors, "blk.1.attn_norm.weight");
    touch_tensor(base, v0, 0, 1);
    lp_stats_t st;
    lp_get_stats(p, &st);
    CHECK(v0->off + v0->size == n1->off && st.layer_entries == 0 && !resident_page(base, p->trip_off[1]) &&
              resident_page(base, (n1->off & ~(uint64_t)(LP_PAGE - 1))),
          "reading blk.0.attn_v (it ends where blk.1.attn_norm starts) records no entry; "
          "the shared page is filled, layer 1's tripwire is not");
    lp_close(p);

    /* 4. Simulated passes. */
    struct { const char *what; int threads; size_t budget; } runs[] = {
        { "1 thread", 1, 0 },
        { "4 threads", THREADS, 0 },
        { "4 threads, 256 MiB budget", THREADS, 256u << 20 },
    };
    for (size_t r = 0; r < sizeof runs / sizeof runs[0]; r++) {
        lp_config_t c = { .budget = runs[r].budget };
        p = open_with(model, &c, &base);
        run_sim(p, base, runs[r].threads);
        char why[128] = "";
        int ok = log_ok(p, why, sizeof why);
        lp_get_stats(p, &st);
        CHECK(ok && st.passes == PASSES && st.layer_entries == (uint64_t)PASSES * (uint64_t)p->n_units &&
                  lp_current_layer(p) == p->n_layers,
              "%s: %d passes logged as exactly %d x (0..%d) in order (%llu entries, %llu evictions)%s%s",
              runs[r].what, PASSES, PASSES, p->n_layers, (unsigned long long)st.layer_entries,
              (unsigned long long)st.evictions, why[0] ? ": " : "", why);
        lp_close(p);
    }

    /* 5. Tripwires off. */
    lp_config_t off = { .no_tripwires = 1 };
    p = open_with(model, &off, &base);
    run_sim(p, base, 1);
    lp_get_stats(p, &st);
    int any_trip = 0;
    for (size_t i = 0; i < p->n_pages; i++) any_trip |= (p->page_state[i] & (LP_PG_TRIP | LP_PG_ARMED)) != 0;
    CHECK(st.layer_entries == 0 && lp_current_layer(p) == -1 && !any_trip,
          "no_tripwires: no tripwire pages and no entries");
    lp_close(p);

    if (failures) { printf("FAIL: %lu failures\n", failures); return 1; }
    printf("PASS: tripwires track the model's layer exactly\n");
    return 0;
}
