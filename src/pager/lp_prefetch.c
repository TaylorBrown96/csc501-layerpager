/*
 * lp_prefetch.c - prefetch worker threads (#19).
 *
 * When the model enters unit u (its tripwire, #18), the handler calls
 * lp_prefetch_plan(), which queues the units ahead in execution order that
 * are missing pages: up to prefetch_depth streamed units (pinned units still
 * cold on the first pass are queued too and don't count toward the depth),
 * and only while they fit in the budget. "i+2 only if it fits" is that budget
 * check. Each unit is queued once at a time, as io_chunk-sized jobs.
 *
 * Worker threads take jobs in order. For each run of pages they claim them
 * with an atomic INFLIGHT bit (pages already present, gone, armed tripwires
 * or claimed by another worker are skipped), read them with O_DIRECT and
 * install them with UFFDIO_COPY, which also wakes any model thread that
 * faulted on them. The fault handler claims the pages of its fills the same
 * way, so the two never both read a page. If the model
 * faults on one anyway (a late prefetch), the handler fills just that page and
 * whichever UFFDIO_COPY comes second gets EEXIST, so at most one page is read
 * twice and nobody waits. Eviction never drops INFLIGHT pages. A job for a
 * unit the model has already passed is dropped.
 *
 * Several workers are needed because UFFDIO_COPY costs about 1.9 us per page
 * (#15), which caps one thread at about 1.6 GB/s. The default of 3 comes from
 * the #21 sweep (docs/design.md, "Tuning").
 */
#define _GNU_SOURCE
#include "lp_internal.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LP_DEFAULT_IO_THREADS 3   /* #21: 10-17% faster than 2 at every cap; 1 can't keep up */
#define LP_DEFAULT_PREFETCH_DEPTH 2
#define LP_JOB_CAP 4096

/* Is the job's unit still ahead of the model (or the one it's in)? */
static int still_ahead(lp_pager_t *p, const lp_job_t *j) {
    int cur = atomic_load(&p->cur_unit);
    if (cur < 0) return 1;
    return (j->unit - cur + p->n_units) % p->n_units <= j->dist0;
}

static void run_job(lp_pager_t *p, const lp_job_t *j, char *buf) {
    size_t pg = j->first;
    while (pg < j->end) {
        if (!still_ahead(p, j)) return;   /* the model passed this unit: drop the rest */
        if (!lp_claim(p, pg)) { pg++; continue; }
        size_t run = pg + 1;
        while (run < j->end && lp_claim(p, run)) run++;
        uint64_t off = (uint64_t)pg * LP_PAGE, len = (uint64_t)(run - pg) * LP_PAGE;
        size_t added = 0;
        int rc = lp_io_read(&p->io, off, len, buf, NULL, 0);
        if (rc == 0) {
            if (off < p->io.size) {
                uint64_t n = (off + len < p->io.size ? off + len : p->io.size) - off;
                atomic_fetch_add(&p->bytes_read, n);
                atomic_fetch_add(&p->prefetch_bytes, n);
            }
            rc = lp_install(p, off, len, buf, &added);
        }
        lp_release(p, pg, run, SIZE_MAX);
        atomic_fetch_add(&p->prefetch_pages, added);
        if (rc) {   /* not fatal: a demand fault will fill these pages */
            fprintf(stderr, "layerpager: prefetch at offset %llu failed: %s\n", (unsigned long long)off,
                    strerror(-rc));
            return;
        }
        pg = run;
    }
}

static void *worker_main(void *arg) {
    lp_pager_t *p = ((void **)arg)[0];
    char *buf = ((void **)arg)[1];
    free(arg);
    for (;;) {
        pthread_mutex_lock(&p->q_lock);
        while (!p->q_stop && p->q_len == 0) pthread_cond_wait(&p->q_cond, &p->q_lock);
        if (p->q_stop) {
            pthread_mutex_unlock(&p->q_lock);
            break;
        }
        lp_job_t j = p->jobs[p->q_head];
        p->q_head = (p->q_head + 1) % p->q_cap;
        p->q_len--;
        pthread_mutex_unlock(&p->q_lock);
        run_job(p, &j, buf);
        atomic_fetch_sub(&p->queued_pages, j.need);
        atomic_fetch_sub(&p->unit_jobs[j.unit], 1);
    }
    return NULL;
}

/* Pages of [first, end) that a prefetch would fill. */
static size_t missing(const lp_pager_t *p, size_t first, size_t end) {
    size_t n = 0;
    for (size_t pg = first; pg < end; pg++)
        n += !(__atomic_load_n(&p->page_state[pg], __ATOMIC_ACQUIRE) &
               (LP_PG_PRESENT | LP_PG_GONE | LP_PG_ARMED | LP_PG_INFLIGHT));
    return n;
}

void lp_prefetch_plan(lp_pager_t *p, int u) {
    if (!p->n_workers) return;
    int depth = p->cfg.prefetch_depth > 0 ? p->cfg.prefetch_depth : LP_DEFAULT_PREFETCH_DEPTH;
    size_t chunk_pages = p->cfg.io_chunk / LP_PAGE;
    int streamed = 0;
    for (int d = 1; d < p->n_units && streamed < depth; d++) {
        int v = (u + d) % p->n_units;
        int pinned = p->policy && p->unit_pinned[v];
        if (!pinned) streamed++;
        if (atomic_load(&p->unit_jobs[v]) > 0) continue;   /* already queued */
        size_t need = 0;
        for (size_t i = 0; i < p->n_ext; i++)
            if (p->ext[i].unit == (uint32_t)v) need += missing(p, p->ext[i].first, p->ext[i].end);
        if (!need) continue;
        if (p->budget_pages && atomic_load(&p->resident_pages) + atomic_load(&p->queued_pages) + need > p->budget_pages)
            break;   /* doesn't fit: nothing further ahead either */

        pthread_mutex_lock(&p->q_lock);
        for (size_t i = 0; i < p->n_ext; i++) {
            if (p->ext[i].unit != (uint32_t)v) continue;
            for (size_t pg = p->ext[i].first; pg < p->ext[i].end && p->q_len < p->q_cap; pg += chunk_pages) {
                size_t end = pg + chunk_pages < p->ext[i].end ? pg + chunk_pages : p->ext[i].end;
                size_t n = missing(p, pg, end);
                if (!n) continue;
                p->jobs[(p->q_head + p->q_len) % p->q_cap] = (lp_job_t){ v, d, pg, end, n };
                p->q_len++;
                atomic_fetch_add(&p->unit_jobs[v], 1);
                atomic_fetch_add(&p->queued_pages, n);
            }
        }
        pthread_cond_broadcast(&p->q_cond);
        pthread_mutex_unlock(&p->q_lock);
    }
}

int lp_prefetch_start(lp_pager_t *p) {
    /* Plans come from the tripwires, and need the unit map. */
    if (p->cfg.no_prefetch || p->cfg.no_tripwires || !p->ext) return 0;
    int n = p->cfg.io_threads > 0 ? p->cfg.io_threads : LP_DEFAULT_IO_THREADS;
    p->q_cap = LP_JOB_CAP;
    p->jobs = calloc(p->q_cap, sizeof *p->jobs);
    p->unit_jobs = calloc((size_t)p->n_units, sizeof *p->unit_jobs);
    p->workers = calloc((size_t)n, sizeof *p->workers);
    p->worker_buf = calloc((size_t)n, sizeof *p->worker_buf);
    if (!p->jobs || !p->unit_jobs || !p->workers || !p->worker_buf) return -ENOMEM;
    pthread_mutex_init(&p->q_lock, NULL);
    pthread_cond_init(&p->q_cond, NULL);
    p->prefetch_inited = 1;

    /* Workers take no signals, so they go to llama.cpp's threads. */
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    int rc = 0;
    for (int i = 0; i < n; i++) {
        p->worker_buf[i] = lp_io_alloc(p->cfg.io_chunk);
        void **arg = malloc(2 * sizeof *arg);
        if (!p->worker_buf[i] || !arg) { free(arg); rc = -ENOMEM; break; }
        arg[0] = p;
        arg[1] = p->worker_buf[i];
        if ((rc = -pthread_create(&p->workers[i], NULL, worker_main, arg)) != 0) { free(arg); break; }
        pthread_setname_np(p->workers[i], "lp-prefetch");
        p->n_workers = i + 1;
    }
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    return rc;
}

void lp_prefetch_stop(lp_pager_t *p) {
    if (p->prefetch_inited) {
        pthread_mutex_lock(&p->q_lock);
        p->q_stop = 1;
        pthread_cond_broadcast(&p->q_cond);
        pthread_mutex_unlock(&p->q_lock);
        for (int i = 0; i < p->n_workers; i++) pthread_join(p->workers[i], NULL);
        pthread_mutex_destroy(&p->q_lock);
        pthread_cond_destroy(&p->q_cond);
        p->prefetch_inited = 0;
    }
    p->n_workers = 0;
    if (p->worker_buf) {
        int n = p->cfg.io_threads > 0 ? p->cfg.io_threads : LP_DEFAULT_IO_THREADS;
        for (int i = 0; i < n; i++) lp_io_free(p->worker_buf[i]);
    }
    free(p->worker_buf);
    free(p->workers);
    free(p->jobs);
    free(p->unit_jobs);
    p->worker_buf = NULL;
    p->workers = NULL;
    p->jobs = NULL;
    p->unit_jobs = NULL;
}
