/*
 * layerpager.c - LayerPager region setup and teardown (#14).
 *
 * lp_open builds the region that replaces llama.cpp's mmap of the model:
 * anonymous, read-only, the size of the file, registered with userfaultfd so
 * every first touch of a page comes to us. It then starts the fault handler
 * thread (lp_fault.c, #15), which fills pages from the file with UFFDIO_COPY.
 *
 * mmap/munmap/madvise are called as raw syscalls: once this library is loaded
 * with LD_PRELOAD as the shim that intercepts those functions (#17), calling
 * the libc versions from in here would come straight back into the shim.
 */
#define _GNU_SOURCE
#include "lp_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef UFFD_USER_MODE_ONLY
#define UFFD_USER_MODE_ONLY 1
#endif
#ifndef USERFAULTFD_IOC_NEW
#define USERFAULTFD_IOC_NEW _IO(0xAA, 0x00)
#endif

static void *raw_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    return (void *)syscall(SYS_mmap, addr, len, prot, flags, fd, off);
}
static int raw_munmap(void *addr, size_t len) { return (int)syscall(SYS_munmap, addr, len); }
static int raw_madvise(void *addr, size_t len, int advice) { return (int)syscall(SYS_madvise, addr, len, advice); }

/* vm.unprivileged_userfaultfd is 0 on the VCL VM and /dev/userfaultfd is
 * root-only, so the user-mode-only syscall is the path that works (#2, #13).
 * With it, kernel-mode accesses to a missing page fail with EFAULT instead of
 * faulting to us, so nothing may read() straight into the region. */
static int open_uffd(void) {
    int fd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
    if (fd >= 0) return fd;
    int err = errno;
    int dev = open("/dev/userfaultfd", O_RDWR | O_CLOEXEC);
    if (dev >= 0) {
        fd = ioctl(dev, USERFAULTFD_IOC_NEW, O_CLOEXEC | O_NONBLOCK);
        close(dev);
        if (fd >= 0) return fd;
    }
    errno = err;
    return -1;
}

static void free_pager(lp_pager_t *p) {
    lp_prefetch_stop(p);  /* workers first: they use the uffd, the region and the file */
    lp_handler_stop(p);   /* before anything the handler uses goes away */
    if (p->base) raw_munmap(p->base, p->len);
    if (p->uffd >= 0) close(p->uffd);
    if (p->io.fd >= 0) lp_io_close(&p->io);
    free(p->page_state);
    free(p->ranges);
    free(p->fifo);
    free(p->in_fifo);
    lp_gguf_free(p->tensors, p->n_tensors);
    free(p->trip_off);
    free(p->log);
    free(p->page_unit);
    free(p->ext);
    free(p->unit_pinned);
    free(p);
}

lp_pager_t *lp_open(const char *gguf_path, const lp_range_t *ranges, size_t n_ranges,
                    const lp_config_t *cfg, void **base_out, size_t *len_out) {
    lp_pager_t *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->uffd = -1;
    p->io.fd = -1;
    p->stop_fd = -1;
    int err;

    if ((err = lp_io_open(&p->io, gguf_path)) != 0) goto fail_err;
    if (p->io.size == 0) { err = -EINVAL; goto fail_err; }
    p->len = (size_t)((p->io.size + LP_PAGE - 1) & ~(uint64_t)(LP_PAGE - 1));
    p->n_pages = p->len / LP_PAGE;

    p->page_state = calloc(p->n_pages, 1);
    if (!p->page_state) goto fail;
    if (n_ranges) {
        p->ranges = malloc(n_ranges * sizeof *ranges);
        if (!p->ranges) goto fail;
        memcpy(p->ranges, ranges, n_ranges * sizeof *ranges);
        p->n_ranges = n_ranges;
    }
    if (cfg) p->cfg = *cfg;
    if (!p->cfg.io_chunk) p->cfg.io_chunk = LP_DEFAULT_IO_CHUNK;
    if (p->cfg.io_chunk % LP_PAGE) { err = -EINVAL; goto fail_err; }
    /* The budget must hold at least the chunk being filled plus one more. */
    if (p->cfg.budget && p->cfg.budget < 2 * p->cfg.io_chunk) { err = -EINVAL; goto fail_err; }
    p->budget_pages = p->cfg.budget / LP_PAGE;
    p->n_chunks = (p->len + p->cfg.io_chunk - 1) / p->cfg.io_chunk;
    p->fifo = calloc(p->n_chunks, sizeof *p->fifo);
    p->in_fifo = calloc(p->n_chunks, 1);
    if (!p->fifo || !p->in_fifo) goto fail;

    /* Layer tracking (#18): one tripwire page per unit, the first page that
     * lies wholly inside the unit's first weight. Layer edges are never
     * page-aligned (#5), so the tensor's first and last pages are shared with
     * its neighbours in the file, and only a page wholly inside it is touched
     * by nothing but the start of its layer. */
    if ((err = lp_gguf_read(gguf_path, &p->tensors, &p->n_tensors, &p->n_layers)) != 0) goto fail_err;
    p->n_units = p->n_layers + 1;
    p->trip_off = malloc((size_t)p->n_units * sizeof *p->trip_off);
    p->log = malloc(LP_LOG_MAX * sizeof *p->log);
    if (!p->trip_off || !p->log) goto fail;
    atomic_store(&p->cur_unit, -1);
    p->last_unit = -1;
    for (int u = 0; u < p->n_units; u++) {
        char name[64];
        if (u < p->n_layers) snprintf(name, sizeof name, "blk.%d.attn_norm.weight", u);
        else snprintf(name, sizeof name, "output_norm.weight");
        const lp_tensor_t *t = lp_gguf_find(p->tensors, p->n_tensors, name);
        uint64_t pg = t ? (t->off + LP_PAGE - 1) & ~(uint64_t)(LP_PAGE - 1) : 0;
        int ok = t && !p->cfg.no_tripwires && pg + LP_PAGE <= t->off + t->size && pg + LP_PAGE <= p->len;
        p->trip_off[u] = ok ? pg : UINT64_MAX;
        if (ok) p->page_state[pg / LP_PAGE] |= LP_PG_TRIP | LP_PG_ARMED;
    }
    /* Residency policy (#20): which units stay resident under the budget. */
    if ((err = lp_policy_init(p)) != 0) goto fail_err;

    if ((p->uffd = open_uffd()) < 0) goto fail;
    struct uffdio_api api = { .api = UFFD_API, .features = 0 };
    if (ioctl(p->uffd, UFFDIO_API, &api) == -1) goto fail;

    /* Read-only like llama.cpp's own mapping: UFFDIO_COPY can still fill it,
     * and a stray write from llama.cpp would crash instead of corrupting weights. */
    void *base = raw_mmap(NULL, p->len, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) goto fail;
    p->base = base;
    /* Keep 4 KiB pages so eviction and the memory budget work page by page. */
    raw_madvise(p->base, p->len, MADV_NOHUGEPAGE);

    struct uffdio_register reg = {
        .range = { .start = (uintptr_t)p->base, .len = p->len },
        .mode = UFFDIO_REGISTER_MODE_MISSING,
    };
    if (ioctl(p->uffd, UFFDIO_REGISTER, &reg) == -1) goto fail;
    p->uffd_ioctls = reg.ioctls;
    if (!(reg.ioctls & ((uint64_t)1 << _UFFDIO_COPY))) { err = -ENOTSUP; goto fail_err; }

    if ((err = lp_handler_start(p)) != 0) goto fail_err;
    if ((err = lp_prefetch_start(p)) != 0) goto fail_err;

    *base_out = p->base;
    *len_out = (size_t)p->io.size;
    return p;

fail:
    err = -errno;
fail_err:
    free_pager(p);
    errno = -err;
    return NULL;
}

int lp_unmap(lp_pager_t *p, void *addr, size_t len) {
    uintptr_t lo = (uintptr_t)addr & ~(uintptr_t)(LP_PAGE - 1);
    uintptr_t hi = ((uintptr_t)addr + len + LP_PAGE - 1) & ~(uintptr_t)(LP_PAGE - 1);
    uintptr_t rlo = (uintptr_t)p->base, rhi = rlo + p->len;
    if (lo < rlo) lo = rlo;
    if (hi > rhi) hi = rhi;
    if (lo >= hi) return 0;   /* not ours */

    /* Mark first, then unmap, so the handler (and prefetcher, #19) stop
     * choosing these pages. A fill already in flight just gets ENOENT from
     * UFFDIO_COPY once the range is gone, and the handler skips it. */
    size_t gone = 0, freed = 0;
    for (uintptr_t a = lo; a < hi; a += LP_PAGE) {
        uint8_t old = __atomic_fetch_or(&p->page_state[(a - rlo) / LP_PAGE], LP_PG_GONE, __ATOMIC_ACQ_REL);
        gone += !(old & LP_PG_GONE);
        freed += (old & (LP_PG_GONE | LP_PG_PRESENT)) == LP_PG_PRESENT;   /* munmap frees it */
    }
    atomic_fetch_add(&p->gone_pages, gone);
    atomic_fetch_sub(&p->resident_pages, freed);
    if (raw_munmap((void *)lo, hi - lo) == -1) return -errno;
    return 0;
}

void lp_close(lp_pager_t *p) {
    if (!p) return;
    lp_prefetch_stop(p);
    lp_handler_stop(p);
    /* Unmap only runs of pages llama.cpp hasn't already unmapped: an address
     * it gave back may belong to some other mapping by now. */
    size_t i = 0;
    while (i < p->n_pages) {
        if (p->page_state[i] & LP_PG_GONE) { i++; continue; }
        size_t j = i;
        while (j < p->n_pages && !(p->page_state[j] & LP_PG_GONE)) j++;
        raw_munmap(p->base + i * LP_PAGE, (j - i) * LP_PAGE);
        i = j;
    }
    p->base = NULL;   /* already handled above */
    free_pager(p);
}

void lp_get_stats(const lp_pager_t *p, lp_stats_t *out) {
    lp_pager_t *q = (lp_pager_t *)p;   /* atomic loads need a non-const pointer */
    out->faults = atomic_load(&q->faults);
    out->prefetch_hits = atomic_load(&q->prefetch_pages);
    out->prefetch_bytes = atomic_load(&q->prefetch_bytes);
    out->late_faults = atomic_load(&q->late_faults);
    out->bytes_read = atomic_load(&q->bytes_read);
    out->evictions = atomic_load(&q->evictions);
    out->stall_ns = atomic_load(&q->stall_ns);
    out->peak_resident = atomic_load(&q->peak_resident);
    out->layer_entries = atomic_load(&q->layer_entries);
    out->passes = atomic_load(&q->passes);
}

int lp_n_layers(const lp_pager_t *p) { return p->n_layers; }

int lp_current_layer(const lp_pager_t *p) { return atomic_load(&((lp_pager_t *)p)->cur_unit); }

size_t lp_layer_log(const lp_pager_t *p, lp_layer_event_t *out, size_t max) {
    size_t n = atomic_load(&((lp_pager_t *)p)->log_len);
    if (n > max) n = max;
    memcpy(out, p->log, n * sizeof *out);
    return n;
}
