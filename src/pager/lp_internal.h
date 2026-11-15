/*
 * lp_internal.h - LayerPager internals, shared by the library's source files
 * and its white-box tests. Not part of the public interface (layerpager.h).
 */
#ifndef LP_INTERNAL_H
#define LP_INTERNAL_H

#include "layerpager.h"
#include "lp_gguf.h"
#include "lp_io.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#define LP_PAGE 4096u

/* Per-page flags in lp_pager.page_state. Set and read with __atomic builtins:
 * the fault handler and lp_unmap (from llama.cpp's thread) both write them. */
#define LP_PG_PRESENT 0x01   /* we filled this page (a hint: a fault on it always refills it) */
#define LP_PG_TRIP 0x02      /* a tripwire page (#18): a fault on it means "the model entered that unit" */
#define LP_PG_ARMED 0x04     /* armed tripwire: never fill it except on its own fault */
#define LP_PG_PINNED 0x08    /* belongs to a pinned unit (#20): never evicted */
#define LP_PG_SHARED 0x10    /* holds bytes of two units (#20): a fault on it fills just this page */
#define LP_PG_INFLIGHT 0x20  /* a prefetch worker claimed it and is reading it (#19) */
#define LP_PG_GONE 0x80      /* llama.cpp unmapped this page (lp_unmap): never touch it again */

#define LP_LOG_MAX 65536     /* layer entries kept in the log */

/* page_unit values besides layer numbers and the output unit (#20) */
#define LP_UNIT_MISC 254     /* token_embd and other non-layer tensors */
#define LP_UNIT_NONE 255     /* the header: no tensor */

/* A run of pages [first, end) that belongs to one unit (#20). */
typedef struct { uint32_t unit; size_t first, end; } lp_extent_t;

/* A prefetch job (#19): pages [first, end) of `unit`, queued when the model
 * was `dist0` units before it. need = pages that were missing then. */
typedef struct { int unit, dist0; size_t first, end, need; } lp_job_t;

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

    /* Layer tracking (#18). Units 0..n_layers-1 are the layers, n_layers is
     * the output tensors. trip_off[u] is the page-aligned offset of unit u's
     * tripwire page, or UINT64_MAX if it has none. */
    lp_tensor_t *tensors;              /* the model's tensor table */
    size_t n_tensors;
    int n_layers, n_units;
    uint64_t *trip_off;
    atomic_int cur_unit;               /* -1 before the first entry */
    int last_unit;                     /* handler only: unit whose tripwire to re-arm next */
    lp_layer_event_t *log;             /* first LP_LOG_MAX entries */
    atomic_size_t log_len;
    atomic_uint_fast64_t layer_entries, passes;

    /* Residency policy (#20). Active when there's a budget and tripwires.
     * The output unit plus as many layers as fit stay resident (pinned).
     * The other layers are streamed: filled on demand and evicted when the
     * model moves on to the next unit. */
    int policy;                        /* 1 = layer-aware residency is on */
    uint8_t *page_unit;                /* per page: the unit of the first tensor on it */
    lp_extent_t *ext;                  /* every unit's page runs, in file order */
    size_t n_ext;
    uint8_t *unit_pinned;              /* per unit */
    uint64_t pinned_bytes;
    int n_pinned_layers;

    /* Prefetch (#19): worker threads fill the units ahead of the model. */
    int prefetch_inited;
    int n_workers;                     /* worker threads running */
    pthread_t *workers;
    void **worker_buf;                 /* io_chunk bytes each, O_DIRECT-aligned */
    pthread_mutex_t q_lock;
    pthread_cond_t q_cond;
    int q_stop;
    lp_job_t *jobs;                    /* ring buffer */
    size_t q_cap, q_head, q_len;
    atomic_int *unit_jobs;             /* per unit: jobs queued or running */
    atomic_size_t queued_pages;        /* pages queued and not yet filled or skipped */
    atomic_uint_fast64_t prefetch_bytes, prefetch_pages, late_faults;

    /* Counters for lp_get_stats */
    atomic_uint_fast64_t faults;         /* fault messages handled */
    atomic_uint_fast64_t bytes_read;     /* bytes read from the file */
    atomic_uint_fast64_t bytes_filled;   /* bytes installed with UFFDIO_COPY */
    atomic_uint_fast64_t stall_ns;       /* per fault: message read -> its chunk filled */
    atomic_uint_fast64_t evictions;      /* chunks evicted to stay under the budget */
    atomic_uint_fast64_t peak_resident;  /* most bytes resident at once */
};

/* Fill the pages of [off, end) that aren't present, gone or armed
 * tripwires, plus the page at `must` (always filled, whatever page_state
 * says). If unit >= 0, pages of other units are skipped too, unless pinned
 * (#20). Offsets are page-aligned and inside the region. Uses p->fill_buf, so
 * only the handler thread may call it. Returns 0, or -errno for an error the
 * pager can't recover from. */
int lp_fill(lp_pager_t *p, uint64_t off, uint64_t end, uint64_t must, int unit);

/* Evict whole chunks, oldest fill first, until `need` more pages fit in the
 * budget (or nothing is left to evict). The chunk at `keep` is never evicted.
 * Handler thread only. */
void lp_make_room(lp_pager_t *p, size_t need, size_t keep);

/* Residency policy (lp_policy.c, #20). init builds page_unit and the extents
 * and, with a budget and tripwires, chooses the pinned set and marks its
 * pages PINNED. evict_unit drops a streamed unit's pages (handler thread only)
 * and returns how many it freed. */
int lp_policy_init(lp_pager_t *p);
size_t lp_evict_unit(lp_pager_t *p, int unit);

/* UFFDIO_COPY [off, off + len) from src: skips pages already there (and
 * wakes them) and a range llama.cpp unmapped meanwhile. Adds the number of
 * pages it newly installed to *added (if not NULL). Returns 0 or -errno. */
int lp_install(lp_pager_t *p, uint64_t off, uint64_t len, const char *src, size_t *added);

/* Claim page pg for a fill by setting INFLIGHT (#19). Fails if someone else
 * holds it, or it needs no filling (present, gone, an armed tripwire).
 * release clears INFLIGHT on [first, end), except on page `skip`. */
int lp_claim(lp_pager_t *p, size_t pg);
void lp_release(lp_pager_t *p, size_t first, size_t end, size_t skip);

/* Prefetch (lp_prefetch.c, #19). plan runs on the handler thread when the
 * model enters unit u, and queues the units ahead. stop is safe to call when
 * start never ran or failed part way. */
int lp_prefetch_start(lp_pager_t *p);
void lp_prefetch_stop(lp_pager_t *p);
void lp_prefetch_plan(lp_pager_t *p, int u);

/* Start / stop the fault handler thread (lp_fault.c). stop is safe to call
 * when start never ran or failed part way. */
int lp_handler_start(lp_pager_t *p);
void lp_handler_stop(lp_pager_t *p);

#endif
