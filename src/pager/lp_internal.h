/*
 * lp_internal.h - LayerPager internals, shared by the library's source files
 * and its white-box tests. Not part of the public interface (layerpager.h).
 */
#ifndef LP_INTERNAL_H
#define LP_INTERNAL_H

#include "layerpager.h"
#include "lp_io.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#define LP_PAGE 4096u

/* Per-page flags in lp_pager.page_state. Set and read with __atomic builtins:
 * the fault handler and lp_unmap (from llama.cpp's thread) both write them. */
#define LP_PG_PRESENT 0x01   /* we filled this page (a hint: a fault on it always refills it) */
#define LP_PG_GONE 0x80      /* llama.cpp unmapped this page (lp_unmap): never touch it again */

struct lp_pager {
    lp_io_t io;              /* O_DIRECT reader for the model file */
    int uffd;                /* userfaultfd the region is registered with */
    char *base;              /* region: region offset == file offset */
    size_t len;              /* region length: file size rounded up to a page */
    size_t n_pages;
    uint8_t *page_state;     /* one LP_PG_* byte per page */
    uint64_t uffd_ioctls;    /* ioctls UFFDIO_REGISTER said the region supports */
    lp_range_t *ranges;      /* copy of the layer map */
    size_t n_ranges;
    lp_config_t cfg;

    /* Fault handler (#15) */
    int stop_fd;             /* eventfd: lp_close writes it to stop the handler */
    pthread_t handler;
    int handler_running;
    void *fill_buf;          /* io_chunk bytes, O_DIRECT-aligned, used only by the handler */

    /* Memory budget (#17). Evicts whole chunks, oldest fill first (FIFO).
     * That's correct but not smart: #20 replaces it with layer-aware eviction. */
    size_t budget_pages;               /* 0 = no limit */
    atomic_size_t resident_pages;      /* pages we filled that are still there */
    atomic_size_t gone_pages;          /* pages lp_unmap gave back */
    uint32_t *fifo;                    /* chunk indices in fill order (ring buffer) */
    uint8_t *in_fifo;                  /* per chunk: queued in fifo */
    size_t n_chunks, fifo_head, fifo_len;

    /* Counters for lp_get_stats */
    atomic_uint_fast64_t faults;         /* fault messages handled */
    atomic_uint_fast64_t bytes_read;     /* bytes read from the file */
    atomic_uint_fast64_t bytes_filled;   /* bytes installed with UFFDIO_COPY */
    atomic_uint_fast64_t stall_ns;       /* per fault: message read -> its chunk filled */
    atomic_uint_fast64_t prefetch_hits;  /* #19 */
    atomic_uint_fast64_t evictions;      /* chunks evicted to stay under the budget */
    atomic_uint_fast64_t peak_resident;  /* most bytes resident at once */
};

/* Fill the pages of [off, end) that aren't present or gone, plus the page at
 * `must` (always filled, whatever page_state says). Offsets are page-aligned
 * and inside the region. Uses p->fill_buf, so only the handler thread may
 * call it. Returns 0, or -errno for an error the pager can't recover from. */
int lp_fill(lp_pager_t *p, uint64_t off, uint64_t end, uint64_t must);

/* Evict whole chunks, oldest fill first, until `need` more pages fit in the
 * budget (or nothing is left to evict). The chunk at `keep` is never evicted.
 * Handler thread only. */
void lp_make_room(lp_pager_t *p, size_t need, size_t keep);

/* Start / stop the fault handler thread (lp_fault.c). stop is safe to call
 * when start never ran or failed part way. */
int lp_handler_start(lp_pager_t *p);
void lp_handler_stop(lp_pager_t *p);

#endif
