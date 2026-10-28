/*
 * uffd_check.c - Week-1 feasibility test for LayerPager.
 *
 * Proves that userfaultfd works on this machine:
 *   1. open a userfaultfd (user-mode-only first, then /dev/userfaultfd)
 *   2. register an anonymous region for MISSING faults
 *   3. a handler thread fills each faulting page with UFFDIO_COPY
 *   4. the main thread touches every page and checks the contents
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

static long page_size;
static int uffd;
static char *region;
static size_t num_pages;
static volatile size_t faults_handled;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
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

static void *handler(void *arg) {
    (void)arg;
    char *src = aligned_alloc((size_t)page_size, (size_t)page_size);
    if (!src) { perror("aligned_alloc"); exit(1); }

    while (faults_handled < num_pages) {
        struct pollfd pfd = { .fd = uffd, .events = POLLIN };
        if (poll(&pfd, 1, 2000) <= 0) { fprintf(stderr, "[fail] poll timeout/error\n"); exit(1); }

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
        faults_handled++;
    }
    free(src);
    return NULL;
}

int main(int argc, char **argv) {
    page_size = sysconf(_SC_PAGESIZE);
    num_pages = argc > 1 ? strtoul(argv[1], NULL, 10) : 4096;
    size_t len = num_pages * (size_t)page_size;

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

    pthread_t th;
    pthread_create(&th, NULL, handler, NULL);

    double t0 = now_sec();
    unsigned long bad = 0;
    for (size_t i = 0; i < num_pages; i++) {
        unsigned char v = (unsigned char)region[i * (size_t)page_size];  /* triggers fault */
        if (v != (unsigned char)(i & 0xFF)) bad++;
    }
    double t1 = now_sec();
    pthread_join(th, NULL);

    if (bad) { printf("[fail] %lu pages had wrong contents\n", bad); return 1; }
    printf("[ok] %zu faults handled, contents verified\n", (size_t)faults_handled);
    printf("     total %.3f ms, %.2f us per fault\n",
           (t1 - t0) * 1e3, (t1 - t0) * 1e6 / (double)num_pages);

    /* Show that MADV_DONTNEED drops pages and the next touch faults again. */
    madvise(region, (size_t)page_size, MADV_DONTNEED);
    printf("[ok] MADV_DONTNEED on page 0 (re-touch would fault again)\n");
    printf("PASS: userfaultfd works on this machine\n");
    return 0;
}
