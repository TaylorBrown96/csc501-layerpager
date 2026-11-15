/*
 * lp_io_test.c - tests for the O_DIRECT reader (src/pager/lp_io.c, #16).
 *
 *   1. Page cache: reading the whole file through lp_io must not add the
 *      file's pages to the page cache (counted with mincore() on a mapping of
 *      the file). Also reports the read throughput.
 *   2. Correctness: explicit edge cases plus random reads (any offset, length
 *      and buffer alignment, including past the end of the file) must match a
 *      plain buffered pread(), with zeros past the end of the file. Guard bytes
 *      around the destination catch writes outside it. Half the reads use a
 *      tiny bounce buffer, so long unaligned reads take many passes.
 *   3. The page cache check itself works: a buffered read of a page that
 *      isn't cached must make mincore report it as cached. (Skipped with a
 *      warning if every page of the file is already cached.)
 *
 * Usage: ./build/lp_io_test <file> [iterations] [seed]
 * Run scripts/bench/drop_caches.sh first, or step 1 has nothing to show.
 */
#define _GNU_SOURCE
#include "lp_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define A LP_IO_ALIGN
#define MAX_LEN (8u << 20)          /* longest random read */
#define GUARD A                     /* guard bytes on each side of the destination */
#define BIG_BOUNCE (4u << 20)
#define TINY_BOUNCE (2 * A)

static lp_io_t io;
static int plain_fd;
static unsigned char *map, *vec;
static size_t n_pages;
static uint64_t rng;
static unsigned char *buf, *ref, *bounce_big, *bounce_tiny;
static unsigned long failures;

static uint64_t rnd(void) {   /* xorshift64 */
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static size_t count_cached(void) {
    if (mincore(map, io.size, vec) == -1) { perror("mincore"); exit(2); }
    size_t n = 0;
    for (size_t i = 0; i < n_pages; i++) n += vec[i] & 1;
    return n;
}

/* Expected bytes: buffered pread of the part inside the file, zeros after. */
static void expected(uint64_t off, size_t len) {
    size_t in_file = off < io.size ? (size_t)((io.size - off) < len ? io.size - off : len) : 0;
    size_t done = 0;
    while (done < in_file) {
        ssize_t n = pread(plain_fd, ref + done, in_file - done, (off_t)(off + done));
        if (n <= 0) { perror("reference pread"); exit(2); }
        done += (size_t)n;
    }
    memset(ref + in_file, 0, len - in_file);
}

/* One checked read: dst sits dst_off bytes past an aligned address. */
static void check(uint64_t off, size_t len, size_t dst_off, int tiny, const char *what) {
    unsigned char *dst = buf + GUARD + dst_off;
    memset(buf, 0xAA, GUARD + dst_off + len + GUARD);
    void *bounce = tiny ? bounce_tiny : bounce_big;
    size_t blen = tiny ? TINY_BOUNCE : BIG_BOUNCE;

    int rc = lp_io_read(&io, off, len, dst, bounce, blen);
    expected(off, len);

    const char *err = NULL;
    if (rc) err = strerror(-rc);
    else if (memcmp(dst, ref, len) != 0) err = "data mismatch";
    else {
        for (size_t i = 0; i < GUARD + dst_off && !err; i++) if (buf[i] != 0xAA) err = "wrote before dst";
        for (size_t i = 0; i < GUARD && !err; i++) if (dst[len + i] != 0xAA) err = "wrote past dst";
    }
    if (err) {
        if (failures < 20)
            printf("[fail] %s: off=%llu len=%zu dst_off=%zu bounce=%s: %s\n", what,
                   (unsigned long long)off, len, dst_off, tiny ? "tiny" : "big", err);
        failures++;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file> [iterations] [seed]\n", argv[0]); return 2; }
    long iters = argc > 2 ? strtol(argv[2], NULL, 10) : 3000;
    rng = argc > 3 ? strtoull(argv[3], NULL, 10) : 0x9E3779B97F4A7C15ull;
    if (!rng) rng = 1;

    int rc = lp_io_open(&io, argv[1]);
    if (rc) { fprintf(stderr, "[fail] lp_io_open: %s\n", strerror(-rc)); return 1; }
    printf("[ok] opened %s with O_DIRECT (%llu bytes)\n", argv[1], (unsigned long long)io.size);

    plain_fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    if (plain_fd < 0) { perror("open"); return 2; }
    map = mmap(NULL, io.size, PROT_READ, MAP_SHARED, plain_fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 2; }
    n_pages = (io.size + A - 1) / A;
    vec = malloc(n_pages);
    buf = lp_io_alloc(GUARD + A + MAX_LEN + GUARD);
    ref = malloc(MAX_LEN + A);
    bounce_big = lp_io_alloc(BIG_BOUNCE);
    bounce_tiny = lp_io_alloc(TINY_BOUNCE);
    if (!vec || !buf || !ref || !bounce_big || !bounce_tiny) { perror("alloc"); return 2; }

    /* 1. Whole file through the fast path: the page cache must not grow. */
    size_t before = count_cached();
    double t0 = now_sec();
    for (uint64_t off = 0; off < io.size; off += BIG_BOUNCE) {
        rc = lp_io_read(&io, off, BIG_BOUNCE, bounce_big, NULL, 0);
        if (rc) { printf("[fail] full read at %llu: %s\n", (unsigned long long)off, strerror(-rc)); return 1; }
    }
    double t1 = now_sec();
    size_t after = count_cached();
    printf("     full read: %.0f MB/s (4 MiB reads, 1 thread)\n", io.size / (t1 - t0) / 1e6);
    if (before > n_pages / 2)
        printf("[warn] %zu of %zu pages were already cached; run scripts/bench/drop_caches.sh first\n",
               before, n_pages);
    if (after > before + 16) {
        printf("[fail] page cache grew by %zu pages during the O_DIRECT read\n", after - before);
        failures++;
    } else {
        printf("[ok] O_DIRECT full read left the page cache alone: %zu -> %zu of %zu pages cached\n",
               before, after, n_pages);
    }

    /* 2a. Edge cases. */
    uint64_t S = io.size, last = S & ~(uint64_t)(A - 1);
    struct { uint64_t off; size_t len; size_t dst_off; const char *what; } edge[] = {
        {0, 0, 0, "empty read"},
        {0, A, 0, "first page, aligned"},
        {0, 1, 0, "first byte"},
        {1, A, 7, "unaligned offset and dst"},
        {5956000, 100, 0, "start of tensor data (unaligned)"},
        /* On ext4 the disk block past EOF is already zero, so this one can't
         * catch a missing zero fill; the aligned past-EOF cases below can. */
        {last, A, 0, "last partial page, aligned (zero tail)"},
        {last + A, A, 0, "first aligned page past end of file"},
        {last + 3 * A, 4 * A, 0, "aligned pages entirely past end of file"},
        {last - A, 3 * A, 0, "aligned read across end of file"},
        {last, (size_t)(S - last), 0, "exactly to end of file"},
        {S - 1, 1, 0, "last byte"},
        {S - 1, 2 * A, 3, "across end of file"},
        {S, 100, 0, "starts at end of file"},
        {S + 5 * A, A, 0, "entirely past end of file, aligned"},
        {S + 123, 77, 9, "entirely past end of file, unaligned"},
        {A - 1, 2, 0, "straddles a block boundary"},
        {3 * A + 5, MAX_LEN - 9, 4095, "long unaligned read"},
    };
    for (size_t i = 0; i < sizeof edge / sizeof edge[0]; i++)
        for (int tiny = 0; tiny <= 1; tiny++) check(edge[i].off, edge[i].len, edge[i].dst_off, tiny, edge[i].what);

    /* Bad bounce buffers must be refused, not overrun. */
    if (lp_io_read(&io, 1, 10, buf + GUARD, NULL, 0) != -EINVAL ||
        lp_io_read(&io, 1, 10, buf + GUARD, bounce_tiny, A) != -EINVAL) {
        printf("[fail] an unaligned read without a usable bounce buffer was not refused\n");
        failures++;
    }
    unsigned long edge_fail = failures;
    printf("%s %zu edge cases x 2 bounce sizes, plus bad-bounce refusal\n",
           edge_fail ? "[fail]" : "[ok]", sizeof edge / sizeof edge[0]);

    /* 2b. Random reads. */
    for (long i = 0; i < iters; i++) {
        uint64_t off;
        size_t len, dst_off;
        switch (rnd() % 4) {
        case 0:   /* fully aligned: the pager's fast path */
            off = (rnd() % (n_pages + 2)) * A;
            len = (size_t)(1 + rnd() % (MAX_LEN / A)) * A;
            dst_off = 0;
            break;
        case 1:   /* small, anything goes */
            off = rnd() % (S + 2 * A);
            len = 1 + rnd() % 9000;
            dst_off = rnd() % A;
            break;
        case 2:   /* large, anything goes */
            off = rnd() % (S + 2 * A);
            len = 1 + rnd() % MAX_LEN;
            dst_off = rnd() % A;
            break;
        default:  /* around the end of the file, aligned or not */
            if (rnd() & 1) {
                off = last + (uint64_t)(rnd() % 7) * A - 3 * A;
                len = (size_t)(1 + rnd() % 8) * A;
                dst_off = 0;
            } else {
                off = S - 3 * A + rnd() % (4 * A);
                len = 1 + rnd() % 20000;
                dst_off = rnd() % A;
            }
            break;
        }
        check(off, len, dst_off, (int)(rnd() & 1), "random");
    }
    printf("%s %ld random reads\n", failures > edge_fail ? "[fail]" : "[ok]", iters);

    /* 3. The mincore check itself works: a buffered read of a page that isn't
     *    cached must make mincore report it as cached. */
    size_t later = count_cached(), idx = SIZE_MAX;
    for (size_t i = 0; i < n_pages && idx == SIZE_MAX; i++)
        if (!(vec[i] & 1)) idx = i;
    if (idx == SIZE_MAX) {
        printf("[warn] every page of the file is already cached, so the mincore check can't be confirmed here\n");
    } else {
        if (pread(plain_fd, ref, A, (off_t)(idx * A)) < 0) { perror("pread"); return 2; }
        count_cached();
        if (vec[idx] & 1) {
            printf("[ok] mincore check works: page %zu went from not cached to cached after a buffered read "
                   "(%zu -> %zu pages cached over the whole test)\n", idx, before, later);
        } else {
            printf("[fail] a buffered read of page %zu didn't show up in mincore, so step 1 proves nothing\n", idx);
            failures++;
        }
    }

    if (failures) { printf("FAIL: %lu failures\n", failures); return 1; }
    printf("PASS: O_DIRECT reader is correct and bypasses the page cache\n");
    return 0;
}
