/*
 * lp_open_test.c - white-box tests for lp_open / lp_unmap / lp_close (#14).
 *
 * It stops the fault handler (#15) right after lp_open and plays its part by
 * hand, so it tests the region itself. (build/lp_fault_test tests the
 * handler.) It checks that:
 *   1. the region is the file's size, page-aligned, read-only and anonymous,
 *      and nothing in it is resident yet
 *   2. UFFDIO_COPY can fill the read-only region, and region offset == file offset
 *   3. registration catches faults: a thread touching a missing page stays
 *      blocked until the fault is answered (by hand here) with UFFDIO_COPY,
 *      then reads the right byte; this is the last, partial page of the file,
 *      so the bytes past the end must read as zero
 *   4. lp_unmap gives back llama.cpp's header range, ignores ranges outside the
 *      region, and lp_close never unmaps an address lp_unmap already gave back
 *   5. lp_close releases everything: repeated open/close leaks no fds or mappings
 *   6. lp_open on a missing file fails with ENOENT
 *
 * Usage: ./build/lp_open_test <model.gguf>
 */
#define _GNU_SOURCE
#include "lp_internal.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define HEADER_END 5955584u   /* llama.cpp's first munmap: [0, 5955584), from the #13 trace */

static unsigned long failures;
#define CHECK(cond, ...) do { \
        if (cond) { printf("[ok] "); } else { printf("[fail] "); failures++; } \
        printf(__VA_ARGS__); printf("\n"); \
    } while (0)

static int count_fds(void) {
    DIR *d = opendir("/proc/self/fd");
    int n = 0;
    for (struct dirent *e; (e = readdir(d));) n += e->d_name[0] != '.';
    closedir(d);
    return n - 1;   /* not counting the DIR's own fd */
}

/* Find the /proc/self/maps line that starts at addr. Returns 1 and fills
 * end/perms/path if there is one. */
static int find_map(uintptr_t addr, uintptr_t *end, char perms[5], char *path, size_t pathlen) {
    FILE *f = fopen("/proc/self/maps", "r");
    char line[512];
    int found = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long lo, hi;
        char pr[5] = "", pa[256] = "";
        if (sscanf(line, "%lx-%lx %4s %*s %*s %*s %255[^\n]", &lo, &hi, pr, pa) >= 3 && lo == addr) {
            *end = hi;
            memcpy(perms, pr, 5);
            snprintf(path, pathlen, "%s", pa);
            found = 1;
            break;
        }
    }
    fclose(f);
    return found;
}

/* Is any byte of [lo, hi) mapped? */
static int any_mapped(uintptr_t lo, uintptr_t hi) {
    FILE *f = fopen("/proc/self/maps", "r");
    char line[512];
    int hit = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long a, b;
        if (sscanf(line, "%lx-%lx", &a, &b) == 2 && a < hi && b > lo) { hit = 1; break; }
    }
    fclose(f);
    return hit;
}

static size_t resident(const lp_pager_t *p) {
    unsigned char *vec = malloc(p->n_pages);
    mincore(p->base, p->len, vec);
    size_t n = 0;
    for (size_t i = 0; i < p->n_pages; i++) n += vec[i] & 1;
    free(vec);
    return n;
}

/* What the handler (#15) will do for one page: read it with O_DIRECT, then UFFDIO_COPY. */
static int fill_page(lp_pager_t *p, uint64_t off, void *buf) {
    int rc = lp_io_read(&p->io, off, LP_PAGE, buf, NULL, 0);
    if (rc) return rc;
    struct uffdio_copy c = { .dst = (uintptr_t)p->base + off, .src = (uintptr_t)buf, .len = LP_PAGE };
    return ioctl(p->uffd, UFFDIO_COPY, &c) == -1 ? -errno : 0;
}

struct toucher { const volatile unsigned char *addr; atomic_int done; unsigned char value; };
static void *touch(void *arg) {
    struct toucher *t = arg;
    t->value = *t->addr;   /* faults; blocks until someone fills the page */
    atomic_store(&t->done, 1);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    const char *model = argv[1];
    int fd = open(model, O_RDONLY);
    if (fd < 0) { perror(model); return 2; }
    off_t fsize = lseek(fd, 0, SEEK_END);
    unsigned char *buf = lp_io_alloc(LP_PAGE);
    int fds0 = count_fds();

    /* 1. The region. */
    lp_range_t r[2] = { {0, 436238752, 49326080}, {1, 485564832, 49326080} };
    lp_config_t cfg = { .prefetch_depth = 1 };
    void *basev;
    size_t len;
    lp_pager_t *p = lp_open(model, r, 2, &cfg, &basev, &len);
    if (!p) { printf("[fail] lp_open: %s\n", strerror(errno)); return 1; }
    /* This test answers faults by hand, so stop the fault handler (#15) that
     * lp_open started. lp_close will call this again, which is fine. */
    lp_handler_stop(p);
    uintptr_t base = (uintptr_t)basev;
    CHECK(len == (size_t)fsize, "lp_open: len_out = %zu = file size", len);
    CHECK(base % LP_PAGE == 0 && p->len % LP_PAGE == 0 && p->len >= len && p->len - len < LP_PAGE,
          "region is page-aligned: %zu bytes (file size rounded up to a page)", p->len);
    CHECK(p->n_ranges == 2 && p->ranges[1].file_off == 485564832 && p->cfg.io_chunk == LP_DEFAULT_IO_CHUNK,
          "layer map and config copied (io_chunk defaulted to %zu)", p->cfg.io_chunk);
    uintptr_t end;
    char perms[5], path[256];
    int m = find_map(base, &end, perms, path, sizeof path);
    CHECK(m && end - base == p->len && strcmp(perms, "r--p") == 0 && path[0] == '\0',
          "/proc/self/maps: %s, %lu bytes, anonymous", m ? perms : "missing", m ? (unsigned long)(end - base) : 0);
    CHECK(resident(p) == 0, "nothing resident before any fault");
    CHECK((p->uffd_ioctls & (1ull << _UFFDIO_COPY)) && (p->uffd_ioctls & (1ull << _UFFDIO_WAKE)),
          "registered for MISSING faults; UFFDIO_COPY and UFFDIO_WAKE available");

    /* 2. Fill one page by hand, then read it: no fault, file bytes, same offset. */
    uint64_t off0 = 436238752ull & ~(uint64_t)(LP_PAGE - 1);   /* start of layer 0 */
    int rc = fill_page(p, off0, buf);
    unsigned char ref[LP_PAGE];
    if (pread(fd, ref, LP_PAGE, (off_t)off0) != LP_PAGE) { perror("pread"); return 2; }
    CHECK(rc == 0 && memcmp((void *)(base + off0), ref, LP_PAGE) == 0 && resident(p) == 1,
          "UFFDIO_COPY fills the read-only region; page at offset %llu matches the file",
          (unsigned long long)off0);

    /* 3. A real fault, answered by hand: the last (partial) page of the file. */
    uint64_t last = ((uint64_t)fsize - 1) & ~(uint64_t)(LP_PAGE - 1);
    uint64_t probe = (uint64_t)fsize - 1;   /* last byte of the file */
    struct toucher t = { .addr = (unsigned char *)(base + probe) };
    pthread_t th;
    pthread_create(&th, NULL, touch, &t);
    struct timespec ms300 = { 0, 300 * 1000 * 1000 };
    nanosleep(&ms300, NULL);
    int blocked = !atomic_load(&t.done);
    CHECK(blocked, "a touch of a missing page blocks (still waiting after 300 ms)");

    struct pollfd pfd = { .fd = p->uffd, .events = POLLIN };
    struct uffd_msg msg;
    int got = poll(&pfd, 1, 1000) == 1 && read(p->uffd, &msg, sizeof msg) == sizeof msg &&
              msg.event == UFFD_EVENT_PAGEFAULT;
    uintptr_t faddr = got ? (uintptr_t)msg.arg.pagefault.address : 0;
    CHECK(got && (faddr & ~(uintptr_t)(LP_PAGE - 1)) == base + last,
          "uffd reported the fault at offset %llu (the last page)", (unsigned long long)(faddr - base));
    rc = fill_page(p, last, buf);
    pthread_join(th, NULL);
    unsigned char want;
    if (pread(fd, &want, 1, (off_t)probe) != 1) { perror("pread"); return 2; }
    const unsigned char *tail = (unsigned char *)(base + (uint64_t)fsize);
    int zero_tail = 1;
    for (uint64_t i = (uint64_t)fsize; i < last + LP_PAGE; i++, tail++) zero_tail &= *tail == 0;
    CHECK(rc == 0 && t.value == want && zero_tail,
          "after UFFDIO_COPY the thread woke and read the file's last byte (0x%02x); the %llu bytes past EOF read as 0",
          t.value, (unsigned long long)(last + LP_PAGE - (uint64_t)fsize));

    /* 4. lp_unmap, the way llama.cpp unmaps the header at the end of loading. */
    void *other = mmap(NULL, LP_PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    rc = lp_unmap(p, other, LP_PAGE);
    *(volatile char *)other = 1;   /* would crash if lp_unmap had unmapped it */
    CHECK(rc == 0 && any_mapped((uintptr_t)other, (uintptr_t)other + LP_PAGE),
          "lp_unmap ignores a range outside the region");
    munmap(other, LP_PAGE);

    rc = lp_unmap(p, (void *)base, HEADER_END);
    size_t gone = 0;
    for (size_t i = 0; i < p->n_pages; i++) gone += (p->page_state[i] & LP_PG_GONE) != 0;
    m = find_map(base + HEADER_END, &end, perms, path, sizeof path);
    CHECK(rc == 0 && !any_mapped(base, base + HEADER_END) && m && end == base + p->len &&
          gone == HEADER_END / LP_PAGE,
          "lp_unmap of the header [0, %u): %zu pages gone, the rest still mapped", HEADER_END, gone);

    /* Something else takes the freed address; lp_close must leave it alone. */
    void *reuse = mmap((void *)base, LP_PAGE, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    int reused = reuse == (void *)base;
    if (reused) *(volatile char *)reuse = 42;

    /* 5. lp_close. */
    lp_close(p);
    CHECK(!any_mapped(base + HEADER_END, base + HEADER_END + len - HEADER_END),
          "lp_close unmapped the rest of the region");
    CHECK(reused && any_mapped(base, base + LP_PAGE) && *(volatile char *)reuse == 42,
          "lp_close left alone a mapping that reused an address lp_unmap gave back");
    if (reused) munmap(reuse, LP_PAGE);
    CHECK(count_fds() == fds0, "fds back to %d after lp_close (uffd and O_DIRECT fd closed)", fds0);

    int leak = 0;
    for (int i = 0; i < 5; i++) {
        p = lp_open(model, NULL, 0, NULL, &basev, &len);
        if (!p) { leak = 1; break; }
        lp_close(p);
        leak |= any_mapped((uintptr_t)basev, (uintptr_t)basev + len);
    }
    CHECK(!leak && count_fds() == fds0, "5 more open/close cycles: no leaked mappings or fds");

    /* 6. Errors. */
    char dir[] = "/tmp/lp_open_test.XXXXXX", missing[64];
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 2; }
    snprintf(missing, sizeof missing, "%s/missing.gguf", dir);
    errno = 0;
    p = lp_open(missing, NULL, 0, NULL, &basev, &len);
    int err = errno;
    rmdir(dir);
    CHECK(p == NULL && err == ENOENT && count_fds() == fds0,
          "lp_open of a missing file: NULL, errno %s, nothing leaked", strerror(err));

    lp_io_free(buf);
    close(fd);
    if (failures) { printf("FAIL: %lu failures\n", failures); return 1; }
    printf("PASS: lp_open/lp_unmap/lp_close behave\n");
    return 0;
}
