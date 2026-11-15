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
#include <sys/syscall.h>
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

static void note_resident(lp_pager_t *p, size_t added) {
    uint64_t now = (uint64_t)(atomic_fetch_add(&p->resident_pages, added) + added) * LP_PAGE;
    uint64_t peak = atomic_load(&p->peak_resident);   /* the handler and prefetch workers both add */
    while (now > peak && !atomic_compare_exchange_weak(&p->peak_resident, &peak, now)) {}
}

/* Set PRESENT on [off, off + len); returns the pages that weren't present. */
static size_t mark_present(lp_pager_t *p, uint64_t off, uint64_t len) {
    size_t added = 0;
    for (uint64_t o = off; o < off + len; o += LP_PAGE)
        added += !(__atomic_fetch_or(&p->page_state[o / LP_PAGE], LP_PG_PRESENT, __ATOMIC_ACQ_REL) & LP_PG_PRESENT);
    if (added) note_resident(p, added);
    return added;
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

int lp_install(lp_pager_t *p, uint64_t off, uint64_t len, const char *src, size_t *added) {
    size_t n = 0;
    while (len > 0) {
        struct uffdio_copy c = {
            .dst = (uintptr_t)p->base + off, .src = (uintptr_t)src, .len = len, .mode = 0,
        };
        if (ioctl(p->uffd, UFFDIO_COPY, &c) == 0) {
            n += mark_present(p, off, len);
            atomic_fetch_add(&p->bytes_filled, len);
            if (added) *added += n;
            return 0;
        }
        int err = errno;
        uint64_t done = c.copy > 0 ? (uint64_t)c.copy : 0;   /* partial progress before the error */
        n += mark_present(p, off, done);
        atomic_fetch_add(&p->bytes_filled, done);
        off += done;
        src += done;
        len -= done;
        if (err == EAGAIN) continue;            /* partial copy, or the mm was changing: retry the rest */
        if (err == EEXIST) {                    /* someone filled this page already */
            n += mark_present(p, off, LP_PAGE);
            wake_page(p, off);
            off += LP_PAGE;
            src += LP_PAGE;
            len -= LP_PAGE;
            continue;
        }
        if (err == ENOENT) break;               /* range no longer registered: llama.cpp unmapped it */
        if (added) *added += n;
        return -err;
    }
    if (added) *added += n;
    return 0;
}

/* Should a fill for the fault at `must` (in `unit`, or -1 for any) install
 * the page at off? The faulting page always; otherwise not if it's gone,
 * already there or an armed tripwire (#18), nor if it belongs to another unit
 * and isn't pinned (#20), so a streamed layer's fill stays inside that layer. */
static int wants(const lp_pager_t *p, uint64_t off, uint64_t must, int unit) {
    if (off == must) return 1;
    uint8_t st = pg_get(p, off / LP_PAGE);
    if (st & (LP_PG_GONE | LP_PG_PRESENT | LP_PG_ARMED | LP_PG_INFLIGHT)) return 0;   /* in flight: a prefetch has it (#19) */
    if (unit >= 0 && p->page_unit && p->page_unit[off / LP_PAGE] != unit && !(st & LP_PG_PINNED)) return 0;
    return 1;
}

int lp_claim(lp_pager_t *p, size_t pg) {
    uint8_t old = __atomic_fetch_or(&p->page_state[pg], LP_PG_INFLIGHT, __ATOMIC_ACQ_REL);
    if (old & LP_PG_INFLIGHT) return 0;   /* someone else is reading it */
    if (old & (LP_PG_PRESENT | LP_PG_GONE | LP_PG_ARMED)) {
        __atomic_fetch_and(&p->page_state[pg], (uint8_t)~LP_PG_INFLIGHT, __ATOMIC_ACQ_REL);
        return 0;
    }
    return 1;
}

void lp_release(lp_pager_t *p, size_t first, size_t end, size_t skip) {
    for (size_t pg = first; pg < end; pg++)
        if (pg != skip) __atomic_fetch_and(&p->page_state[pg], (uint8_t)~LP_PG_INFLIGHT, __ATOMIC_ACQ_REL);
}

/* Take the page at off for this fill: the faulting page always (it isn't
 * claimed, since a prefetch may already hold it), any other wanted page only
 * if this fill wins the claim, so a prefetch worker and the handler never
 * both read it (#19). */
static int take(lp_pager_t *p, uint64_t off, uint64_t must, int unit) {
    if (off == must) return 1;
    return wants(p, off, must, unit) && lp_claim(p, off / LP_PAGE);
}

int lp_fill(lp_pager_t *p, uint64_t off, uint64_t end, uint64_t must, int unit) {
    while (off < end) {
        if (!take(p, off, must, unit)) {
            off += LP_PAGE;
            continue;
        }
        uint64_t run = off + LP_PAGE;   /* extend over pages that also need filling */
        while (run < end && take(p, run, must, unit)) run += LP_PAGE;
        size_t skip = (must >= off && must < run) ? must / LP_PAGE : SIZE_MAX;   /* not ours to release */
        int rc = lp_io_read(&p->io, off, run - off, p->fill_buf, NULL, 0);
        if (rc == 0) {
            if (off < p->io.size) atomic_fetch_add(&p->bytes_read, (run < p->io.size ? run : p->io.size) - off);
            rc = lp_install(p, off, run - off, p->fill_buf, NULL);
        }
        lp_release(p, off / LP_PAGE, run / LP_PAGE, skip);
        if (rc) return rc;
        off = run;
    }
    return 0;
}

/* ---- Memory budget (#17): evict whole chunks, oldest fill first. ---- */

static void fifo_push(lp_pager_t *p, size_t c) {
    if (p->in_fifo[c]) return;
    p->fifo[(p->fifo_head + p->fifo_len) % p->n_chunks] = (uint32_t)c;
    p->fifo_len++;
    p->in_fifo[c] = 1;
}

static size_t fifo_pop(lp_pager_t *p) {
    size_t c = p->fifo[p->fifo_head];
    p->fifo_head = (p->fifo_head + 1) % p->n_chunks;
    p->fifo_len--;
    p->in_fifo[c] = 0;
    return c;
}

/* Drop chunk c's pages with MADV_DONTNEED (skipping pages llama.cpp gave
 * back). A model thread that touches one again just faults and gets it
 * refilled. madvise is a raw syscall: the shim swallows libc madvise calls on
 * the region. */
static void evict_chunk(lp_pager_t *p, size_t c) {
    uint64_t lo = (uint64_t)c * p->cfg.io_chunk, hi = lo + p->cfg.io_chunk;
    if (hi > p->len) hi = p->len;
    size_t freed = 0;
    for (uint64_t off = lo; off < hi;) {   /* skip gone, pinned (#20) and in-flight (#19) pages */
        if (pg_get(p, off / LP_PAGE) & (LP_PG_GONE | LP_PG_PINNED | LP_PG_INFLIGHT)) { off += LP_PAGE; continue; }
        uint64_t run = off;
        while (run < hi && !(pg_get(p, run / LP_PAGE) & (LP_PG_GONE | LP_PG_PINNED | LP_PG_INFLIGHT))) run += LP_PAGE;
        syscall(SYS_madvise, p->base + off, run - off, MADV_DONTNEED);   /* ENOMEM if unmapped meanwhile: fine */
        for (uint64_t o = off; o < run; o += LP_PAGE)
            freed += (__atomic_fetch_and(&p->page_state[o / LP_PAGE], (uint8_t)~LP_PG_PRESENT, __ATOMIC_ACQ_REL) &
                      LP_PG_PRESENT) != 0;
        off = run;
    }
    atomic_fetch_sub(&p->resident_pages, freed);
    atomic_fetch_add(&p->evictions, 1);
}

void lp_make_room(lp_pager_t *p, size_t need, size_t keep) {
    if (!p->budget_pages) return;
    size_t tries = p->fifo_len;   /* each queued chunk is looked at once at most */
    while (atomic_load(&p->resident_pages) + need > p->budget_pages && p->fifo_len > 0 && tries-- > 0) {
        size_t c = fifo_pop(p);
        if (c == keep) { fifo_push(p, c); continue; }   /* never evict the chunk we're filling */
        evict_chunk(p, c);
    }
}

/* ---- Layer tracking (#18): tripwire pages. ---- */

/* Arm unit u's tripwire: mark it so fills skip it, and drop it if it's there,
 * so the next time the model starts unit u it faults. */
static void arm_tripwire(lp_pager_t *p, int u) {
    uint64_t off = p->trip_off[u];
    if (off == UINT64_MAX) return;
    uint8_t *s = &p->page_state[off / LP_PAGE];
    if (__atomic_fetch_or(s, LP_PG_ARMED, __ATOMIC_ACQ_REL) & LP_PG_GONE) return;
    syscall(SYS_madvise, p->base + off, LP_PAGE, MADV_DONTNEED);   /* raw: the shim swallows libc madvise */
    if (__atomic_fetch_and(s, (uint8_t)~LP_PG_PRESENT, __ATOMIC_ACQ_REL) & LP_PG_PRESENT)
        atomic_fetch_sub(&p->resident_pages, 1);
}

/* A (non-duplicate) fault on a tripwire page: the model just started that
 * unit. Record it and re-arm the unit before it, which the model has finished
 * with: its first weight is only read at its start. */
static void on_tripwire(lp_pager_t *p, uint64_t off) {
    int u = -1;
    for (int i = 0; i < p->n_units; i++)
        if (p->trip_off[i] == off) { u = i; break; }
    if (u < 0) return;
    __atomic_fetch_and(&p->page_state[off / LP_PAGE], (uint8_t)~LP_PG_ARMED, __ATOMIC_ACQ_REL);   /* filled now */
    if (u == p->last_unit) return;   /* refault inside the same unit (e.g. evicted meanwhile): not an entry */
    if (p->last_unit >= 0) {
        arm_tripwire(p, p->last_unit);
        lp_evict_unit(p, p->last_unit);   /* streamed layers only (#20); no-op without a policy */
    }
    p->last_unit = u;
    atomic_store(&p->cur_unit, u);
    lp_prefetch_plan(p, u);   /* queue the units ahead (#19) */
    atomic_fetch_add(&p->layer_entries, 1);
    if (u == 0) atomic_fetch_add(&p->passes, 1);
    size_t i = atomic_load(&p->log_len);
    if (i < LP_LOG_MAX) {
        p->log[i] = (lp_layer_event_t){ .t_ns = now_ns(), .unit = u };
        atomic_store(&p->log_len, i + 1);
    }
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
        if (pg_get(p, off / LP_PAGE) & LP_PG_TRIP) on_tripwire(p, off);
        uint64_t chunk = p->cfg.io_chunk;
        uint64_t start = off / chunk * chunk, end = start + chunk;
        if (end > p->len) end = p->len;
        size_t c = (size_t)(start / chunk);
        int unit = -1;
        if (p->policy) {
            unit = p->page_unit[off / LP_PAGE];
            /* Fill just this page for token_embd (a token reads one row), and
             * for a page on the edge between two units: page_unit names only
             * the first of them, and filling that unit's chunk while the
             * model is in the other would load pages it won't use yet. */
            if (unit >= p->n_units || (pg_get(p, off / LP_PAGE) & LP_PG_SHARED)) {
                start = off;
                end = off + LP_PAGE;
            }
        }
        /* A prefetch is reading this page right now but the model got here
         * first: fill just this page. Whichever UFFDIO_COPY lands second gets
         * EEXIST and skips it, so nobody waits on anybody (#19). */
        if (pg_get(p, off / LP_PAGE) & LP_PG_INFLIGHT) {
            atomic_fetch_add(&p->late_faults, 1);
            start = off;
            end = off + LP_PAGE;
        }
        if (p->budget_pages) {
            size_t need = 0;   /* pages this fill may add */
            for (uint64_t o = start; o < end; o += LP_PAGE) need += wants(p, o, off, unit);
            lp_make_room(p, need, c);
        }
        int rc = lp_fill(p, start, end, off, unit);
        if (rc) {
            fprintf(stderr, "layerpager: filling the page at offset %llu failed: %s\n",
                    (unsigned long long)off, strerror(-rc));
            abort();
        }
        if (p->budget_pages) fifo_push(p, c);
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
