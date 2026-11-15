/*
 * lp_fault_test.c - tests for the fault handler thread (src/pager/lp_fault.c, #15).
 *
 *   1. Sequential scan: one thread touches every page. The whole region must
 *      then equal the file byte for byte, with exactly one fault per 4 MiB
 *      chunk and every file byte read exactly once.
 *   2. Concurrency: 4 threads (like llama.cpp's -t 4) touch random pages, and
 *      also all hit the same chunks at the same moment. Every page they read
 *      must match the file, and no page may be read from the file twice.
 *   3. Gone pages: after lp_unmap of llama.cpp's header range, a fault in the
 *      chunk that straddles it must fill only the live pages.
 *   4. Stale state: pages dropped behind the pager's back (MADV_DONTNEED
 *      without updating page_state) must be refilled on the next touch, not
 *      leave the thread waiting.
 *   5. The handler stops promptly when asked (lp_close).
 *   6. Memory budget (#17): with a 64 MiB budget, two full scans and 4
 *      random threads still read the right bytes, the pager never holds more
 *      than the budget, and its resident count matches mincore.
 * A 300 s watchdog turns any hang (a fault nobody answers) into a failure.
 *
 * Usage: ./build/lp_fault_test <model.gguf>
 */
#define _GNU_SOURCE
#include "lp_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define HEADER_END 5955584u   /* llama.cpp's first munmap (#13) */
#define CHUNK LP_DEFAULT_IO_CHUNK
#define THREADS 4

static const char *model;
static int ref_fd;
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

static lp_pager_t *open_pager(char **base, size_t *len) {
    void *b;
    /* Tripwires off: this test checks chunk filling with exact fault counts;
     * build/lp_layer_test tests the tripwires (#18). */
    lp_config_t cfg = { .no_tripwires = 1 };
    lp_pager_t *p = lp_open(model, NULL, 0, &cfg, &b, len);
    if (!p) { printf("[fail] lp_open: %s\n", strerror(errno)); exit(1); }
    *base = b;
    return p;
}

/* Does page `off` of the region match the file? (Bytes past EOF must be 0.) */
static int page_ok(const char *base, size_t fsize, uint64_t off, char *tmp) {
    size_t n = off < fsize ? (fsize - off < LP_PAGE ? fsize - off : LP_PAGE) : 0;
    if (n && pread(ref_fd, tmp, n, (off_t)off) != (ssize_t)n) return 0;
    memset(tmp + n, 0, LP_PAGE - n);
    return memcmp(base + off, tmp, LP_PAGE) == 0;
}

struct worker {
    char *base;
    size_t fsize, n_pages;
    unsigned seed;
    int n_random;   /* random page touches after the shared-chunk rounds */
    pthread_barrier_t *bar;
    unsigned long bad, touched;
};

static void *worker_main(void *arg) {
    struct worker *w = arg;
    char *tmp = malloc(LP_PAGE);
    /* All threads hit the same chunks at the same moment: same seed for this part. */
    unsigned shared = 12345;
    for (int round = 0; round < 64; round++) {
        uint64_t chunk = (uint64_t)(rand_r(&shared) % (w->n_pages * LP_PAGE / CHUNK)) * CHUNK;
        pthread_barrier_wait(w->bar);
        for (uint64_t off = chunk; off < chunk + CHUNK && off < w->n_pages * LP_PAGE; off += 64 * LP_PAGE) {
            w->bad += !page_ok(w->base, w->fsize, off, tmp);
            w->touched++;
        }
    }
    /* Then random pages, different per thread. */
    for (int i = 0; i < w->n_random; i++) {
        uint64_t off = (uint64_t)(rand_r(&w->seed) % w->n_pages) * LP_PAGE;
        w->bad += !page_ok(w->base, w->fsize, off, tmp);
        w->touched++;
    }
    free(tmp);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    model = argv[1];
    ref_fd = open(model, O_RDONLY);
    if (ref_fd < 0) { perror(model); return 2; }
    signal(SIGALRM, on_alarm);
    alarm(300);

    char *base;
    size_t fsize;
    lp_stats_t st;

    /* 1. Sequential scan, then compare the whole region with the file. */
    lp_pager_t *p = open_pager(&base, &fsize);
    double t0 = now_sec();
    volatile char sink = 0;
    for (uint64_t off = 0; off < p->len; off += LP_PAGE) sink += base[off];
    double t1 = now_sec();
    (void)sink;
    lp_get_stats(p, &st);
    size_t chunks = (p->len + CHUNK - 1) / CHUNK;
    printf("     scan: %.0f MB/s, %.1f us per fault (one 4 MiB chunk each)\n",
           fsize / (t1 - t0) / 1e6, st.stall_ns / 1e3 / (double)(st.faults ? st.faults : 1));
    CHECK(st.faults == chunks, "sequential scan: %llu faults = %zu chunks", (unsigned long long)st.faults, chunks);
    CHECK(st.bytes_read == fsize, "every file byte read exactly once (%llu bytes)", (unsigned long long)st.bytes_read);
    char *blk = malloc(64u << 20);
    int same = 1;
    for (uint64_t off = 0; off < fsize && same; off += 64u << 20) {
        size_t n = fsize - off < (64u << 20) ? fsize - off : (64u << 20);
        if (pread(ref_fd, blk, n, (off_t)off) != (ssize_t)n) { perror("pread"); return 2; }
        same = memcmp(base + off, blk, n) == 0;
    }
    for (uint64_t off = fsize; off < p->len && same; off++) same = base[off] == 0;
    free(blk);
    CHECK(same, "the whole region equals the file byte for byte (and zeros past EOF)");
    lp_get_stats(p, &st);
    CHECK(st.faults == chunks, "reading it all back caused no more faults");

    /* 5 (first half). Stopping the idle handler is quick; unmapping 2 GB of
     * filled pages takes longer, and that's munmap, not the handler. */
    t0 = now_sec();
    lp_handler_stop(p);
    t1 = now_sec();
    lp_close(p);
    double t2 = now_sec();
    CHECK(t1 - t0 < 0.05, "handler stopped in %.2f ms (then lp_close freed the filled 2 GB in %.0f ms)",
          (t1 - t0) * 1e3, (t2 - t1) * 1e3);

    /* 2. Concurrency. */
    p = open_pager(&base, &fsize);
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, THREADS);
    struct worker w[THREADS];
    pthread_t th[THREADS];
    for (int i = 0; i < THREADS; i++) {
        w[i] = (struct worker){ .base = base, .fsize = fsize, .n_pages = p->n_pages, .seed = 1000u + i, .n_random = 20000, .bar = &bar };
        pthread_create(&th[i], NULL, worker_main, &w[i]);
    }
    unsigned long bad = 0, touched = 0;
    for (int i = 0; i < THREADS; i++) {
        pthread_join(th[i], NULL);
        bad += w[i].bad;
        touched += w[i].touched;
    }
    lp_get_stats(p, &st);
    size_t present = 0;
    for (size_t i = 0; i < p->n_pages; i++) present += (p->page_state[i] & LP_PG_PRESENT) != 0;
    CHECK(bad == 0, "%d threads, %lu page reads (with all threads hitting the same chunks together): all match the file",
          THREADS, touched);
    CHECK(st.bytes_read <= fsize && st.bytes_read <= (uint64_t)present * LP_PAGE,
          "no page read from the file twice: %llu bytes read for %zu pages filled, %llu faults",
          (unsigned long long)st.bytes_read, present, (unsigned long long)st.faults);
    lp_close(p);

    /* 3. A chunk that straddles the header llama.cpp unmapped. */
    p = open_pager(&base, &fsize);
    lp_unmap(p, base, HEADER_END);
    char *tmp = malloc(LP_PAGE);
    int ok = page_ok(base, fsize, HEADER_END, tmp);
    lp_get_stats(p, &st);
    uint64_t chunk_end = (HEADER_END / CHUNK + 1) * CHUNK;
    CHECK(ok && st.faults == 1 && st.bytes_read == chunk_end - HEADER_END,
          "fault at the first live page after the header: filled only [%u, %llu), %llu bytes",
          HEADER_END, (unsigned long long)chunk_end, (unsigned long long)st.bytes_read);

    /* 4. Pages dropped behind the pager's back are refilled, not left hanging. */
    uint64_t lo = 436238752ull & ~(uint64_t)(LP_PAGE - 1);   /* layer 0 */
    for (uint64_t off = lo; off < lo + CHUNK; off += LP_PAGE) (void)*(volatile char *)(base + off);
    madvise(base + lo, CHUNK, MADV_DONTNEED);   /* page_state still says PRESENT */
    lp_get_stats(p, &st);
    uint64_t faults0 = st.faults;
    int refill_ok = 1;
    for (uint64_t off = lo; off < lo + CHUNK; off += 16 * LP_PAGE) refill_ok &= page_ok(base, fsize, off, tmp);
    lp_get_stats(p, &st);
    CHECK(refill_ok && st.faults > faults0,
          "after MADV_DONTNEED behind the pager's back, touched pages were refilled correctly (%llu more faults)",
          (unsigned long long)(st.faults - faults0));

    /* 5 (second half). lp_close right after activity. */
    t0 = now_sec();
    lp_close(p);
    t1 = now_sec();
    CHECK(t1 - t0 < 0.2, "lp_close after activity: %.1f ms", (t1 - t0) * 1e3);

    /* 6. Memory budget (#17): 64 MiB = 16 chunks. Scan the whole file twice,
     *    then 4 threads at random. Contents must stay right, the pager must
     *    never go over budget, and its resident count must match mincore. */
    lp_config_t bcfg = { .budget = 64u << 20, .no_tripwires = 1 };
    void *bb;
    p = lp_open(model, NULL, 0, &bcfg, &bb, &fsize);
    if (!p) { printf("[fail] lp_open with a budget: %s\n", strerror(errno)); return 1; }
    base = bb;
    int scan_ok = 1;
    for (int pass = 0; pass < 2; pass++)
        for (uint64_t off = 0; off < p->len; off += 37 * LP_PAGE) scan_ok &= page_ok(base, fsize, off, tmp);
    for (int i = 0; i < THREADS; i++) {
        w[i] = (struct worker){ .base = base, .fsize = fsize, .n_pages = p->n_pages, .seed = 2000u + i, .n_random = 300, .bar = &bar };
        pthread_create(&th[i], NULL, worker_main, &w[i]);
    }
    bad = 0;
    for (int i = 0; i < THREADS; i++) {
        pthread_join(th[i], NULL);
        bad += w[i].bad;
    }
    lp_handler_stop(p);   /* quiesce, so the counts below are stable */
    lp_get_stats(p, &st);
    unsigned char *vec = malloc(p->n_pages);
    mincore(base, p->len, vec);
    size_t really = 0;
    for (size_t i = 0; i < p->n_pages; i++) really += vec[i] & 1;
    free(vec);
    size_t counted = atomic_load(&p->resident_pages);
    CHECK(scan_ok && bad == 0, "64 MiB budget: 2 full scans and %d threads at random, every page read matches the file",
          THREADS);
    CHECK(st.peak_resident <= bcfg.budget && st.evictions > 0,
          "never over budget: peak %.1f MiB of %.0f MiB, %llu chunks evicted",
          st.peak_resident / 1048576.0, bcfg.budget / 1048576.0, (unsigned long long)st.evictions);
    CHECK(counted == really, "resident count matches mincore: %zu pages counted, %zu really resident",
          counted, really);
    lp_close(p);

    free(tmp);
    close(ref_fd);
    if (failures) { printf("FAIL: %lu failures\n", failures); return 1; }
    printf("PASS: the fault handler fills pages correctly\n");
    return 0;
}
