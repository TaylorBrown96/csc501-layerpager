/*
 * uffd_check.c - Week-1 feasibility test for LayerPager.
 *
 * Proves that userfaultfd works on this machine:
 *   1. open a userfaultfd (user-mode-only first, then /dev/userfaultfd)
 *   2. register an anonymous region for MISSING faults
 *   3. a handler thread fills each faulting page with UFFDIO_COPY
 *   4. the main thread touches every page and checks the contents
 *   5. MADV_DONTNEED drops the middle half of the region; mincore() must show
 *      those pages gone, and touching every page again must fault exactly
 *      once per dropped page (and never for the pages that were kept)
 * Prints the average time per fault, a rough lower bound on pager overhead
 * before any disk I/O.
 *
 * Usage: ./build/uffd_check [num_pages]   (default 4096 pages = 16 MiB)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifndef UFFD_USER_MODE_ONLY
#define UFFD_USER_MODE_ONLY 1
#endif
#ifndef USERFAULTFD_IOC_NEW
#define USERFAULTFD_IOC_NEW _IO(0xAA, 0x00)
#endif

#define WATCHDOG_SEC 30   /* a fault nobody answers would hang the toucher forever */

static long page_size;
static int uffd;
static char *region;
static size_t num_pages;
static atomic_size_t faults_handled;
static atomic_bool stop_handler;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static void on_alarm(int sig) {
    (void)sig;
    static const char msg[] = "[fail] timed out: a page fault was never resolved\n";
    ssize_t r = write(STDERR_FILENO, msg, sizeof msg - 1);
    (void)r;
    _exit(1);
}

static int open_uffd(void) {
    int fd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
    if (fd >= 0) { printf("[ok] userfaultfd syscall (UFFD_USER_MODE_ONLY)\n"); return fd; }
    int err = errno;
    int dev = open("/dev/userfaultfd", O_RDWR | O_CLOEXEC);
    if (dev >= 0) {
        fd = ioctl(dev, USERFAULTFD_IOC_NEW, O_CLOEXEC | O_NONBLOCK);
        close(dev);
        if (fd >= 0) { printf("[ok] userfaultfd via /dev/userfaultfd\n"); return fd; }
    }
    fprintf(stderr, "[fail] userfaultfd syscall: %s\n", strerror(err));
    fprintf(stderr, "  try: sudo sysctl -w vm.unprivileged_userfaultfd=1\n"
                    "  or run this test with sudo\n");
    return -1;
}

/* Runs until main sets stop_handler, so it can serve the re-faults after
 * MADV_DONTNEED as well as the first-touch faults. */
static void *handler(void *arg) {
    (void)arg;
    char *src = aligned_alloc((size_t)page_size, (size_t)page_size);
    if (!src) { perror("aligned_alloc"); exit(1); }

    while (!atomic_load(&stop_handler)) {
        struct pollfd pfd = { .fd = uffd, .events = POLLIN };
        int pr = poll(&pfd, 1, 100);   /* short timeout so the stop flag is seen */
        if (pr < 0) { if (errno == EINTR) continue; perror("poll"); exit(1); }
        if (pr == 0) continue;

        struct uffd_msg msg;
        ssize_t n = read(uffd, &msg, sizeof msg);
        if (n < 0 && errno == EAGAIN) continue;
        if (n != sizeof msg) { perror("read uffd"); exit(1); }
        if (msg.event != UFFD_EVENT_PAGEFAULT) continue;

        uintptr_t addr = (uintptr_t)msg.arg.pagefault.address & ~((uintptr_t)page_size - 1);
        size_t idx = (addr - (uintptr_t)region) / (size_t)page_size;
        memset(src, (int)(idx & 0xFF), (size_t)page_size);   /* stand-in for reading weights */

        struct uffdio_copy copy = {
            .dst = addr, .src = (uintptr_t)src, .len = (uint64_t)page_size, .mode = 0,
        };
        if (ioctl(uffd, UFFDIO_COPY, &copy) == -1 && errno != EEXIST) {
            perror("UFFDIO_COPY"); exit(1);
        }
        atomic_fetch_add(&faults_handled, 1);
    }
    free(src);
    return NULL;
}

/* Read one byte of every page (faulting in any missing ones) and count pages
 * whose contents don't match what the handler should have written. */
static size_t touch_all(void) {
    size_t bad = 0;
    for (size_t i = 0; i < num_pages; i++) {
        unsigned char v = (unsigned char)region[i * (size_t)page_size];
        if (v != (unsigned char)(i & 0xFF)) bad++;
    }
    return bad;
}

static size_t count_resident(unsigned char *vec) {
    if (mincore(region, num_pages * (size_t)page_size, vec) == -1) { perror("mincore"); exit(1); }
    size_t n = 0;
    for (size_t i = 0; i < num_pages; i++) n += vec[i] & 1;
    return n;
}

int main(int argc, char **argv) {
    page_size = sysconf(_SC_PAGESIZE);
    num_pages = argc > 1 ? strtoul(argv[1], NULL, 10) : 4096;
    if (num_pages == 0) { fprintf(stderr, "usage: %s [num_pages >= 1]\n", argv[0]); return 2; }
    size_t len = num_pages * (size_t)page_size;
    signal(SIGALRM, on_alarm);

    if ((uffd = open_uffd()) < 0) return 1;

    struct uffdio_api api = { .api = UFFD_API, .features = 0 };
    if (ioctl(uffd, UFFDIO_API, &api) == -1) { perror("UFFDIO_API"); return 1; }
    printf("[ok] UFFDIO_API (features=0x%llx)\n", (unsigned long long)api.features);

    region = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) { perror("mmap"); return 1; }

    struct uffdio_register reg = {
        .range = { .start = (uintptr_t)region, .len = len },
        .mode = UFFDIO_REGISTER_MODE_MISSING,
    };
    if (ioctl(uffd, UFFDIO_REGISTER, &reg) == -1) { perror("UFFDIO_REGISTER"); return 1; }
    printf("[ok] registered %zu pages (%.1f MiB)\n", num_pages, len / 1048576.0);

    unsigned char *vec = malloc(num_pages);
    if (!vec) { perror("malloc"); return 1; }

    pthread_t th;
    pthread_create(&th, NULL, handler, NULL);

    /* Phase 1: first touch. Every page is missing, so each one faults once. */
    alarm(WATCHDOG_SEC);
    double t0 = now_sec();
    size_t bad = touch_all();
    double t1 = now_sec();
    alarm(0);
    size_t faults1 = atomic_load(&faults_handled);

    if (bad) { printf("[fail] %zu pages had wrong contents\n", bad); return 1; }
    if (faults1 != num_pages) {
        printf("[fail] %zu faults on first touch, expected %zu\n", faults1, num_pages);
        return 1;
    }
    printf("[ok] %zu faults handled, contents verified\n", faults1);
    printf("     total %.3f ms, %.2f us per fault\n",
           (t1 - t0) * 1e3, (t1 - t0) * 1e6 / (double)num_pages);

    /* Phase 2: drop the middle half with MADV_DONTNEED, then touch everything
     * again. Dropped pages must be missing again (mincore) and fault once each;
     * kept pages must not fault at all. */
    size_t drop_first = num_pages / 4, drop_n = num_pages / 2;
    if (drop_n == 0) { drop_first = 0; drop_n = num_pages; }

    size_t res_before = count_resident(vec);
    if (madvise(region + drop_first * (size_t)page_size, drop_n * (size_t)page_size,
                MADV_DONTNEED) == -1) {
        perror("[fail] madvise(MADV_DONTNEED)");
        return 1;
    }
    size_t res_after = count_resident(vec);
    if (res_before != num_pages || res_after != num_pages - drop_n) {
        printf("[fail] mincore: %zu -> %zu resident, expected %zu -> %zu\n",
               res_before, res_after, num_pages, num_pages - drop_n);
        return 1;
    }
    printf("[ok] MADV_DONTNEED dropped pages %zu..%zu (mincore: %zu -> %zu resident)\n",
           drop_first, drop_first + drop_n - 1, res_before, res_after);

    alarm(WATCHDOG_SEC);
    t0 = now_sec();
    bad = touch_all();
    t1 = now_sec();
    alarm(0);
    size_t faults2 = atomic_load(&faults_handled) - faults1;

    atomic_store(&stop_handler, true);
    pthread_join(th, NULL);

    if (bad) { printf("[fail] %zu pages had wrong contents after re-touch\n", bad); return 1; }
    if (faults2 != drop_n) {
        printf("[fail] re-touch caused %zu faults, expected %zu (one per dropped page)\n",
               faults2, drop_n);
        return 1;
    }
    printf("[ok] re-touch: %zu new faults (= pages dropped), kept pages did not fault, "
           "all %zu pages verified\n", faults2, num_pages);
    printf("     re-touch total %.3f ms\n", (t1 - t0) * 1e3);

    free(vec);
    printf("PASS: userfaultfd works on this machine\n");
    return 0;
}
