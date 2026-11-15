/*
 * lp_evict_test.c - tests for the residency policy (src/pager/lp_policy.c, #20).
 *
 * For budgets of 400M, 850M and 1350M (what fits under 25/50/75% caps):
 *   1. The plan: pinned bytes plus the reserve for streamed layers fit in the
 *      budget, the pinned set is as large as fits, and the pinned layers are
 *      spread evenly (gaps between them differ by at most 1).
 *   2. Three simulated passes with 4 threads (lp_sim.h), checking bytes
 *      against the file:
 *      - every byte checked matches the file
 *      - the pager never holds more than the budget
 *      - passes 2 and 3 each read only the streamed layers (their pages, give
 *        or take a few edge pages)
 *      - afterwards every pinned page is resident and no streamed page is
 *        (the pass ends in the pinned output unit, so the last streamed layer
 *        was evicted on the way in)
 *      - the resident count matches mincore
 *   3. Without a budget nothing is pinned or evicted.
 *
 * Usage: ./build/lp_evict_test <model.gguf>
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
#include <unistd.h>

#define MIB (1024.0 * 1024.0)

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

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    const char *model = argv[1];
    int fd = open(model, O_RDONLY);
    if (fd < 0) { perror(model); return 2; }
    signal(SIGALRM, on_alarm);
    alarm(600);

    size_t budgets[] = { 400u << 20, 850u << 20, 1350u << 20 };
    for (size_t b = 0; b < sizeof budgets / sizeof budgets[0]; b++) {
        lp_config_t cfg = { .budget = budgets[b], .no_prefetch = 1 };   /* eviction alone; lp_prefetch_test covers both */
        void *bv;
        size_t flen;
        lp_pager_t *p = lp_open(model, NULL, 0, &cfg, &bv, &flen);
        if (!p) { printf("[fail] lp_open: %s\n", strerror(errno)); return 1; }
        const char *base = bv;
        printf("== budget %.0f MiB\n", budgets[b] / MIB);

        /* 1. The plan. */
        uint64_t *bytes = calloc((size_t)p->n_units, sizeof *bytes);
        for (size_t i = 0; i < p->n_ext; i++)
            if (p->ext[i].unit < (uint32_t)p->n_units) bytes[p->ext[i].unit] += (p->ext[i].end - p->ext[i].first) * LP_PAGE;
        uint64_t max_layer = 0;
        for (int L = 0; L < p->n_layers; L++)
            if (bytes[L] > max_layer) max_layer = bytes[L];
        uint64_t reserve = 2 * max_layer + p->cfg.io_chunk + (16u << 20);
        int out_pinned = p->unit_pinned[p->n_layers];
        uint64_t avail = budgets[b] > reserve + (out_pinned ? bytes[p->n_layers] : 0)
                             ? budgets[b] - reserve - (out_pinned ? bytes[p->n_layers] : 0) : 0;
        int k = p->n_pinned_layers, first = -1, last = -1, gmin = 1 << 30, gmax = 0;
        for (int L = 0, prev = -1; L < p->n_layers; L++) {
            if (!p->unit_pinned[L]) continue;
            if (first < 0) first = L;
            last = L;
            if (prev >= 0) {
                if (L - prev < gmin) gmin = L - prev;
                if (L - prev > gmax) gmax = L - prev;
            }
            prev = L;
        }
        CHECK(p->policy && out_pinned && p->pinned_bytes + reserve <= budgets[b] &&
                  (k == p->n_layers || avail - (uint64_t)k * max_layer < max_layer) && (k < 2 || gmax - gmin <= 1),
              "plan: output + %d layers pinned (%.0f MiB), reserve %.0f MiB, total %.0f of %.0f MiB; "
              "as many layers as fit, spread evenly (first %d, last %d, gaps %d-%d)",
              k, p->pinned_bytes / MIB, reserve / MIB, (p->pinned_bytes + reserve) / MIB, budgets[b] / MIB,
              first, last, k ? gmin : 0, k ? gmax : 0);

        /* What a pass after the first should read: the streamed layers'
         * pages that aren't pinned (pages shared with a pinned neighbour are). */
        uint64_t streamed = 0;
        for (size_t pg = 0; pg < p->n_pages; pg++) {
            int u = p->page_unit[pg];
            streamed += u < p->n_layers && !p->unit_pinned[u] && !(p->page_state[pg] & LP_PG_PINNED);
        }
        streamed *= LP_PAGE;

        /* 2. Three passes, one at a time so each pass's reads can be measured. */
        unsigned long bad = 0;
        uint64_t read_at[4];
        lp_stats_t st;
        lp_get_stats(p, &st);
        read_at[0] = st.bytes_read;
        for (int pass = 0; pass < 3; pass++) {
            bad += lp_sim_run(p, base, 4, pass, 1, fd);
            lp_get_stats(p, &st);
            read_at[pass + 1] = st.bytes_read;
        }
        uint64_t r2 = read_at[2] - read_at[1], r3 = read_at[3] - read_at[2];
        CHECK(bad == 0, "every checked byte matches the file");
        CHECK(st.peak_resident <= budgets[b], "never over budget: peak %.1f MiB of %.0f MiB (%llu evictions)",
              st.peak_resident / MIB, budgets[b] / MIB, (unsigned long long)st.evictions);
        double lo = streamed * 0.99, hi = streamed * 1.01 + (1u << 20);
        CHECK(r2 >= lo && r2 <= hi && r3 >= lo && r3 <= hi,
              "pass 1 read %.0f MiB; passes 2 and 3 read %.1f and %.1f MiB, the streamed layers being %.1f MiB",
              (read_at[1] - read_at[0]) / MIB, r2 / MIB, r3 / MIB, streamed / MIB);

        lp_handler_stop(p);   /* quiesce for a stable look at residency */
        unsigned char *vec = malloc(p->n_pages);
        mincore(p->base, p->len, vec);
        size_t really = 0, pinned_missing = 0, streamed_left = 0;
        for (size_t pg = 0; pg < p->n_pages; pg++) {
            int res = vec[pg] & 1, u = p->page_unit[pg];
            uint8_t s = p->page_state[pg];
            really += res;
            if ((s & LP_PG_PINNED) && !(s & (LP_PG_GONE | LP_PG_ARMED)) && !res) pinned_missing++;
            if (u < p->n_layers && !p->unit_pinned[u] && !(s & LP_PG_PINNED) && res) streamed_left++;
        }
        free(vec);
        CHECK(pinned_missing == 0 && streamed_left == 0,
              "after the passes: every pinned page is resident, no streamed page is (%zu, %zu)",
              pinned_missing, streamed_left);
        size_t counted = atomic_load(&p->resident_pages);
        CHECK(counted == really, "resident count matches mincore: %zu counted, %zu really resident", counted, really);
        free(bytes);
        lp_close(p);
    }

    /* 3. No budget: no policy. */
    void *bv;
    size_t flen;
    lp_pager_t *p = lp_open(model, NULL, 0, NULL, &bv, &flen);
    lp_sim_run(p, bv, 4, 0, 2, -1);
    lp_stats_t st;
    lp_get_stats(p, &st);
    int any_pinned = 0;
    for (size_t pg = 0; pg < p->n_pages; pg++) any_pinned |= (p->page_state[pg] & LP_PG_PINNED) != 0;
    CHECK(!p->policy && !any_pinned && st.evictions == 0, "no budget: nothing pinned, nothing evicted");
    lp_close(p);

    close(fd);
    if (failures) { printf("FAIL: %lu failures\n", failures); return 1; }
    printf("PASS: pinned layers stay, streamed layers are evicted, and the budget holds\n");
    return 0;
}
