/*
 * lp_prefetch_test.c - tests for the prefetch workers (src/pager/lp_prefetch.c, #19).
 *
 * The simulated model (lp_sim.h) runs 4 passes with 4 threads, an 850 MiB
 * budget and llama.cpp-like compute time (73 us per MiB), once without
 * prefetch and once with 2 workers and depth 2. With prefetch:
 *   1. every checked byte matches the file
 *   2. the pager never holds more than the budget
 *   3. in passes 2-4, at least 85% of the bytes read come from prefetch
 *   4. passes 2-4 read no more than the streamed layers plus 2% (late
 *      prefetches read at most a page twice)
 *   5. the layer log is still exact (4 x 0..36)
 *   6. passes are faster than without prefetch
 *   7. once quiet, no page is left INFLIGHT and the resident count matches mincore
 *
 * Usage: ./build/lp_prefetch_test <model.gguf>
 */
#define _GNU_SOURCE
#include "lp_internal.h"
#include "lp_sim.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define MIB (1024.0 * 1024.0)
#define PASSES 4
#define COMPUTE_NS_PER_MIB 73000ull
#define BUDGET (850ull << 20)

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

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

struct result { double pass_ms; uint64_t read, prefetched, late, peak; unsigned long bad; int log_ok; uint64_t streamed; };

static struct result run(const char *model, int fd, int prefetch, int check_quiet) {
    lp_config_t cfg = { .budget = BUDGET, .no_prefetch = !prefetch, .io_threads = 2, .prefetch_depth = 2 };
    void *bv;
    size_t flen;
    lp_pager_t *p = lp_open(model, NULL, 0, &cfg, &bv, &flen);
    if (!p) { printf("[fail] lp_open: %s\n", strerror(errno)); exit(1); }
    struct result r = { 0 };
    for (size_t pg = 0; pg < p->n_pages; pg++) {
        int u = p->page_unit[pg];
        r.streamed += u < p->n_layers && !p->unit_pinned[u] && !(p->page_state[pg] & LP_PG_PINNED);
    }
    r.streamed *= LP_PAGE;

    r.bad = lp_sim_run_ex(p, bv, 4, 0, 1, fd, COMPUTE_NS_PER_MIB);   /* pass 1: cold */
    lp_stats_t a, b;
    lp_get_stats(p, &a);
    double t0 = now_sec();
    r.bad += lp_sim_run_ex(p, bv, 4, 1, PASSES - 1, fd, COMPUTE_NS_PER_MIB);
    double t1 = now_sec();
    lp_get_stats(p, &b);
    r.pass_ms = (t1 - t0) * 1e3 / (PASSES - 1);
    r.read = (b.bytes_read - a.bytes_read) / (PASSES - 1);
    r.prefetched = (b.prefetch_bytes - a.prefetch_bytes) / (PASSES - 1);
    r.late = b.late_faults;
    r.peak = b.peak_resident;

    lp_layer_event_t *ev = malloc(LP_LOG_MAX * sizeof *ev);
    size_t n = lp_layer_log(p, ev, LP_LOG_MAX);
    r.log_ok = n == (size_t)PASSES * (size_t)p->n_units;
    for (size_t i = 0; r.log_ok && i < n; i++) r.log_ok = ev[i].unit == (int)(i % (size_t)p->n_units);
    free(ev);

    if (check_quiet) {
        lp_prefetch_stop(p);   /* quiesce: workers, then the handler */
        lp_handler_stop(p);
        unsigned char *vec = malloc(p->n_pages);
        mincore(p->base, p->len, vec);
        size_t really = 0, inflight = 0;
        for (size_t pg = 0; pg < p->n_pages; pg++) {
            really += vec[pg] & 1;
            inflight += (p->page_state[pg] & LP_PG_INFLIGHT) != 0;
        }
        free(vec);
        size_t counted = atomic_load(&p->resident_pages);
        CHECK(inflight == 0 && counted == really,
              "once quiet: %zu pages left in flight; resident count %zu, mincore %zu", inflight, counted, really);
    }
    lp_close(p);
    return r;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    const char *model = argv[1];
    int fd = open(model, O_RDONLY);
    if (fd < 0) { perror(model); return 2; }
    signal(SIGALRM, on_alarm);
    alarm(900);

    struct result off = run(model, fd, 0, 0);
    printf("     without prefetch: %.0f ms per pass, %.1f MiB read per pass\n", off.pass_ms, off.read / MIB);
    struct result on = run(model, fd, 1, 1);
    printf("     with prefetch:    %.0f ms per pass, %.1f MiB read per pass (%.1f MiB by prefetch), %llu late faults\n",
           on.pass_ms, on.read / MIB, on.prefetched / MIB, (unsigned long long)on.late);

    CHECK(on.bad == 0 && off.bad == 0, "every checked byte matches the file (with and without prefetch)");
    CHECK(on.peak <= BUDGET && off.peak <= BUDGET, "never over budget: peak %.1f MiB with prefetch, %.1f without (of %.0f)",
          on.peak / MIB, off.peak / MIB, BUDGET / MIB);
    CHECK(on.prefetched >= on.read * 0.85, "%.1f%% of the bytes read in passes 2-4 came from prefetch",
          on.read ? 100.0 * (double)on.prefetched / (double)on.read : 0.0);
    CHECK(on.read <= on.streamed * 1.02 + (1u << 20), "passes 2-4 read %.1f MiB each, the streamed layers being %.1f MiB",
          on.read / MIB, on.streamed / MIB);
    CHECK(on.log_ok && off.log_ok, "layer log exact with prefetch on and off (%d x 0..36)", PASSES);
    CHECK(on.pass_ms < off.pass_ms, "prefetch makes passes faster: %.0f ms vs %.0f ms (%.2fx)", on.pass_ms, off.pass_ms,
          off.pass_ms / on.pass_ms);

    close(fd);
    if (failures) { printf("FAIL: %lu failures\n", failures); return 1; }
    printf("PASS: prefetch fills ahead of the model, within the budget\n");
    return 0;
}
