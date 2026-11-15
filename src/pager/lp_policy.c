/*
 * lp_policy.c - which units stay resident, and evicting the rest (#20).
 *
 * Units are the layers 0..n-1, the output tensors (unit n), and "misc"
 * (token_embd, which a token reads only one row of). With a budget, the pager
 * pins the output unit plus as many layers as fit, leaving room for two
 * streamed layers in flight and a little for misc. The other layers are
 * streamed: filled on demand, and evicted as soon as the model enters the
 * next unit (the tripwire tells us, #18). Nothing reads a layer's weights
 * again until the next token.
 *
 * Bytes read per token = all layers - pinned layers (+ a token_embd row), and
 * that doesn't depend on which layers are pinned. So the pinned layers are
 * spread evenly over the model: then prefetch (#19) can load the next
 * streamed layer while llama.cpp computes the pinned ones in between.
 */
#define _GNU_SOURCE
#include "lp_internal.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MISC_RESERVE (16u << 20)   /* token_embd rows and stray pages */

static int tensor_unit(const lp_pager_t *p, const lp_tensor_t *t) {
    if (t->layer >= 0 && t->layer < p->n_layers) return t->layer;
    if (strncmp(t->name, "output", 6) == 0) return p->n_layers;   /* output.weight, output_norm.weight */
    return LP_UNIT_MISC;
}

int lp_policy_init(lp_pager_t *p) {
    if (p->n_layers <= 0 || p->n_layers >= LP_UNIT_MISC - 1) return 0;   /* not a layered model we know */
    p->page_unit = malloc(p->n_pages);
    p->ext = calloc(p->n_tensors, sizeof *p->ext);
    p->unit_pinned = calloc((size_t)p->n_units, 1);
    if (!p->page_unit || !p->ext || !p->unit_pinned) return -ENOMEM;
    memset(p->page_unit, LP_UNIT_NONE, p->n_pages);

    /* Page runs per unit, in file order: tensors are sorted by offset, so
     * neighbouring tensors of the same unit merge into one run. */
    for (size_t i = 0; i < p->n_tensors; i++) {
        const lp_tensor_t *t = &p->tensors[i];
        uint32_t u = (uint32_t)tensor_unit(p, t);
        size_t first = t->off / LP_PAGE, end = (t->off + t->size + LP_PAGE - 1) / LP_PAGE;
        if (end > p->n_pages) end = p->n_pages;
        for (size_t pg = first; pg < end; pg++) {
            if (p->page_unit[pg] == LP_UNIT_NONE) p->page_unit[pg] = (uint8_t)u;
            else if (p->page_unit[pg] != u) p->page_state[pg] |= LP_PG_SHARED;   /* a layer edge (#5) */
        }
        lp_extent_t *last = p->n_ext ? &p->ext[p->n_ext - 1] : NULL;
        if (last && last->unit == u && last->end >= first) {
            if (end > last->end) last->end = end;
        } else {
            p->ext[p->n_ext++] = (lp_extent_t){ u, first, end };
        }
    }

    /* Residency only matters with a budget, and needs tripwires to know when
     * a streamed layer is done. */
    if (!p->budget_pages || p->cfg.no_tripwires) return 0;

    uint64_t *bytes = calloc((size_t)p->n_units, sizeof *bytes);
    if (!bytes) return -ENOMEM;
    for (size_t i = 0; i < p->n_ext; i++)
        if (p->ext[i].unit < (uint32_t)p->n_units) bytes[p->ext[i].unit] += (p->ext[i].end - p->ext[i].first) * LP_PAGE;
    uint64_t max_layer = 0;
    for (int L = 0; L < p->n_layers; L++)
        if (bytes[L] > max_layer) max_layer = bytes[L];

    uint64_t budget = (uint64_t)p->budget_pages * LP_PAGE;
    uint64_t reserve = 2 * max_layer + p->cfg.io_chunk + MISC_RESERVE;   /* two streamed layers in flight */
    uint64_t out = bytes[p->n_layers];
    uint64_t avail = 0;
    if (budget >= out + reserve) {
        p->unit_pinned[p->n_layers] = 1;   /* every token reads all of it (#5) */
        p->pinned_bytes = out;
        avail = budget - out - reserve;
    } else if (budget > reserve) {
        avail = budget - reserve;
    }
    int k = max_layer ? (int)(avail / max_layer) : 0;
    if (k > p->n_layers) k = p->n_layers;
    /* Spread k pinned layers evenly over n: layer L is pinned when
     * floor((L+1)k/n) > floor(Lk/n). */
    for (int L = 0; L < p->n_layers; L++)
        if ((int64_t)(L + 1) * k / p->n_layers > (int64_t)L * k / p->n_layers) {
            p->unit_pinned[L] = 1;
            p->pinned_bytes += bytes[L];
            p->n_pinned_layers++;
        }
    free(bytes);

    for (size_t i = 0; i < p->n_ext; i++)
        if (p->ext[i].unit < (uint32_t)p->n_units && p->unit_pinned[p->ext[i].unit])
            for (size_t pg = p->ext[i].first; pg < p->ext[i].end; pg++) p->page_state[pg] |= LP_PG_PINNED;
    p->policy = 1;
    return 0;
}

size_t lp_evict_unit(lp_pager_t *p, int unit) {
    if (!p->policy || unit < 0 || unit >= p->n_units || p->unit_pinned[unit]) return 0;
    size_t freed = 0;
    for (size_t i = 0; i < p->n_ext; i++) {
        if (p->ext[i].unit != (uint32_t)unit) continue;
        size_t pg = p->ext[i].first;
        while (pg < p->ext[i].end) {
            /* a run of pages that are present and neither pinned nor gone */
            uint8_t st = __atomic_load_n(&p->page_state[pg], __ATOMIC_ACQUIRE);
            if (!(st & LP_PG_PRESENT) || (st & (LP_PG_PINNED | LP_PG_GONE | LP_PG_INFLIGHT))) { pg++; continue; }
            size_t run = pg;
            while (run < p->ext[i].end) {
                uint8_t s = __atomic_load_n(&p->page_state[run], __ATOMIC_ACQUIRE);
                if (!(s & LP_PG_PRESENT) || (s & (LP_PG_PINNED | LP_PG_GONE | LP_PG_INFLIGHT))) break;
                run++;
            }
            syscall(SYS_madvise, p->base + pg * LP_PAGE, (run - pg) * LP_PAGE, MADV_DONTNEED);   /* raw: see lp_shim.c */
            for (size_t q = pg; q < run; q++)
                freed += (__atomic_fetch_and(&p->page_state[q], (uint8_t)~LP_PG_PRESENT, __ATOMIC_ACQ_REL) &
                          LP_PG_PRESENT) != 0;
            pg = run;
        }
    }
    if (freed) {
        atomic_fetch_sub(&p->resident_pages, freed);
        atomic_fetch_add(&p->evictions, 1);
    }
    return freed;
}
