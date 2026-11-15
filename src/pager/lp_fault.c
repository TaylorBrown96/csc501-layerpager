/*
 * lp_fault.c - the fault handler thread (#15).
 *
 * One thread reads fault messages from the userfaultfd. For a fault at page P
 * it fills the io_chunk-aligned chunk around P: it reads the pages that aren't
 * there yet with O_DIRECT into an aligned buffer, then installs them with
 * UFFDIO_COPY, which also wakes every thread waiting on those pages. A chunk
 * per fault (4 MiB by default) means a full pass over the model takes about
 * 500 faults instead of 514,000.
 *
 * page_state is a hint, not the truth: the faulting page itself is always
 * filled (or, if the kernel says it's already there, just woken), so a wrong
 * PRESENT bit can never leave a thread waiting forever.
 *
 * If a fill fails in a way we can't recover from, the handler aborts the
 * process: otherwise the faulting thread would wait forever, and a silent hang
 * is worse than a crash for a benchmark.
 */
#define _GNU_SOURCE
#include "lp_internal.h"

#include <errno.h>
#include <linux/userfaultfd.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint8_t pg_get(const lp_pager_t *p, size_t i) {
    return __atomic_load_n(&p->page_state[i], __ATOMIC_ACQUIRE);
}

static void pg_set(lp_pager_t *p, size_t i, uint8_t flags) {
    __atomic_fetch_or(&p->page_state[i], flags, __ATOMIC_RELEASE);
}

static void mark_present(lp_pager_t *p, uint64_t off, uint64_t len) {
    for (uint64_t o = off; o < off + len; o += LP_PAGE) pg_set(p, o / LP_PAGE, LP_PG_PRESENT);
}

static void wake_page(lp_pager_t *p, uint64_t off) {
    struct uffdio_range r = { .start = (uintptr_t)p->base + off, .len = LP_PAGE };
    ioctl(p->uffd, UFFDIO_WAKE, &r);   /* fails only if the page was unmapped; nobody waits then */
}

/* Is the page at off really mapped? (mincore works on anonymous memory.) */
static int resident(const lp_pager_t *p, uint64_t off) {
    unsigned char v = 0;
    return mincore(p->base + off, LP_PAGE, &v) == 0 && (v & 1);
}

/* Install [off, off + len) from src with UFFDIO_COPY. Pages that are already
 * there are skipped (and woken). If llama.cpp unmapped the range meanwhile,
 * the rest is skipped. */
static int install(lp_pager_t *p, uint64_t off, uint64_t len, const char *src) {
    while (len > 0) {
        struct uffdio_copy c = {
            .dst = (uintptr_t)p->base + off, .src = (uintptr_t)src, .len = len, .mode = 0,
        };
        if (ioctl(p->uffd, UFFDIO_COPY, &c) == 0) {
            mark_present(p, off, len);
            atomic_fetch_add(&p->bytes_filled, len);
            return 0;
        }
        int err = errno;
        uint64_t done = c.copy > 0 ? (uint64_t)c.copy : 0;   /* partial progress before the error */
        mark_present(p, off, done);
        atomic_fetch_add(&p->bytes_filled, done);
        off += done;
        src += done;
        len -= done;
        if (err == EAGAIN) continue;            /* partial copy, or the mm was changing: retry the rest */
        if (err == EEXIST) {                    /* someone filled this page already */
            pg_set(p, off / LP_PAGE, LP_PG_PRESENT);
            wake_page(p, off);
            off += LP_PAGE;
            src += LP_PAGE;
            len -= LP_PAGE;
            continue;
        }
        if (err == ENOENT) return 0;            /* range no longer registered: llama.cpp unmapped it */
        return -err;
    }
    return 0;
}

int lp_fill(lp_pager_t *p, uint64_t off, uint64_t end, uint64_t must) {
    while (off < end) {
        uint8_t st = pg_get(p, off / LP_PAGE);
        if ((st & LP_PG_GONE) || ((st & LP_PG_PRESENT) && off != must)) {
            off += LP_PAGE;
            continue;
        }
        uint64_t run = off + LP_PAGE;   /* extend over pages that also need filling */
        while (run < end) {
            uint8_t s = pg_get(p, run / LP_PAGE);
            if ((s & LP_PG_GONE) || ((s & LP_PG_PRESENT) && run != must)) break;
            run += LP_PAGE;
        }
        int rc = lp_io_read(&p->io, off, run - off, p->fill_buf, NULL, 0);
        if (rc) return rc;
        if (off < p->io.size) atomic_fetch_add(&p->bytes_read, (run < p->io.size ? run : p->io.size) - off);
        if ((rc = install(p, off, run - off, p->fill_buf)) != 0) return rc;
        off = run;
    }
    return 0;
}

static void handle_fault(lp_pager_t *p, uintptr_t addr) {
    uint64_t t0 = now_ns();
    uint64_t off = (addr - (uintptr_t)p->base) & ~(uint64_t)(LP_PAGE - 1);
    if (off >= p->len) return;   /* not in the region: can't happen */
    /* Count it before filling: UFFDIO_COPY wakes the faulting thread, and it
     * must see its own fault in the stats. (stall_ns can only be added after.) */
    atomic_fetch_add(&p->faults, 1);

    /* Several threads faulting in one chunk send several messages. If the
     * first fill already covered this page, just wake the waiter. */
    if ((pg_get(p, off / LP_PAGE) & LP_PG_PRESENT) && resident(p, off)) {
        wake_page(p, off);
    } else {
        uint64_t chunk = p->cfg.io_chunk;
        uint64_t start = off / chunk * chunk, end = start + chunk;
        if (end > p->len) end = p->len;
        int rc = lp_fill(p, start, end, off);
        if (rc) {
            fprintf(stderr, "layerpager: filling the page at offset %llu failed: %s\n",
                    (unsigned long long)off, strerror(-rc));
            abort();
        }
    }
    atomic_fetch_add(&p->stall_ns, now_ns() - t0);
}

static void *handler_main(void *arg) {
    lp_pager_t *p = arg;
    struct pollfd pfd[2] = { { .fd = p->uffd, .events = POLLIN }, { .fd = p->stop_fd, .events = POLLIN } };
    struct uffd_msg msgs[32];
    for (;;) {
        if (poll(pfd, 2, -1) < 0) {
            if (errno == EINTR) continue;
            perror("layerpager: poll");
            abort();
        }
        if (pfd[1].revents & POLLIN) break;   /* lp_close */
        if (!(pfd[0].revents & POLLIN)) continue;
        ssize_t n = read(p->uffd, msgs, sizeof msgs);
        if (n < 0) {
            if (errno == EAGAIN || errno == EINTR) continue;
            perror("layerpager: read userfaultfd");
            abort();
        }
        for (size_t k = 0; k < (size_t)n / sizeof msgs[0]; k++)
            if (msgs[k].event == UFFD_EVENT_PAGEFAULT)
                handle_fault(p, (uintptr_t)msgs[k].arg.pagefault.address);
    }
    return NULL;
}

int lp_handler_start(lp_pager_t *p) {
    p->stop_fd = eventfd(0, EFD_CLOEXEC);
    if (p->stop_fd < 0) return -errno;
    p->fill_buf = lp_io_alloc(p->cfg.io_chunk);
    if (!p->fill_buf) return -ENOMEM;

    /* The handler takes no signals, so they go to llama.cpp's threads. */
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    int rc = pthread_create(&p->handler, NULL, handler_main, p);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    if (rc) return -rc;
    pthread_setname_np(p->handler, "lp-fault");
    p->handler_running = 1;
    return 0;
}

void lp_handler_stop(lp_pager_t *p) {
    if (p->handler_running) {
        uint64_t one = 1;
        ssize_t w = write(p->stop_fd, &one, sizeof one);
        (void)w;
        pthread_join(p->handler, NULL);
        p->handler_running = 0;
    }
    if (p->stop_fd >= 0) close(p->stop_fd);
    p->stop_fd = -1;
    lp_io_free(p->fill_buf);
    p->fill_buf = NULL;
}
