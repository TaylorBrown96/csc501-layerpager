/*
 * layerpager.h - planned public interface for the LayerPager library.
 * This is a starting point; change it freely as the design firms up.
 */
#ifndef LAYERPAGER_H
#define LAYERPAGER_H

#include <stddef.h>
#include <stdint.h>

/* One extent (contiguous byte range) of a layer inside the GGUF file: one row of
 * `scripts/analysis/gguf_layers.py --csv`. A layer can have more than one extent
 * (layer 21 of qwen2.5-3b has two), so treat a layer as the list of its extents. */
typedef struct {
    int      layer;      /* -1 for non-layer tensors (embeddings, output) */
    uint64_t file_off;   /* absolute offset in the file */
    uint64_t len;        /* bytes */
} lp_range_t;

typedef struct {
    int    prefetch_depth;   /* layers to load ahead: 1 = i+1, 2 = i+1 and i+2 */
    int    evict_behind;     /* drop layer i-1 when entering layer i */
    size_t io_chunk;         /* bytes per O_DIRECT read */
    int    io_threads;       /* background loader threads */
    size_t budget;           /* most bytes of the region resident at once; 0 = no limit.
                                Over budget, the pager evicts before it fills. */
    int    no_tripwires;     /* 1 = don't track which layer the model is in (#18) */
    int    no_prefetch;      /* 1 = no prefetch threads (#19); io_threads 0 = the default, 3 */
} lp_config_t;

/* Default io_chunk (#16), from the fio numbers in docs/experiment-plan.md (#12):
 * one thread reads about 7.1 GB/s with 4 MiB O_DIRECT reads but only 2.8 GB/s
 * with 1 MiB, and needing fewer loader threads leaves more of the 4 vCPUs to
 * llama.cpp. Must be a multiple of the page size. #21 tunes it per limit. */
#define LP_DEFAULT_IO_CHUNK (4u << 20)

typedef struct lp_pager lp_pager_t;

/* Open the model file (O_DIRECT), build a read-only anonymous region the size
 * of the file in which region offset == file offset, and register all of it
 * with userfaultfd for MISSING faults (#14). The fault handler (#15) and
 * prefetch threads (#19) start here too once they exist.
 * *base_out gets the region, which replaces llama.cpp's mmap of the file, and
 * *len_out gets the file size. ranges/cfg are copied (cfg may be NULL).
 * Every page of the file is served from the file, header included, so it
 * doesn't matter which bytes llama.cpp reads through the region.
 * Returns NULL with errno set on failure. */
lp_pager_t *lp_open(const char *gguf_path, const lp_range_t *ranges, size_t n_ranges,
                    const lp_config_t *cfg, void **base_out, size_t *len_out);

/* The shim calls this for llama.cpp's munmap of [addr, addr + len): the part
 * that overlaps the region is marked gone and unmapped (len is rounded up to
 * whole pages, as munmap does). The part outside the region is not touched.
 * Returns 0, or -errno from munmap. */
int lp_unmap(lp_pager_t *p, void *addr, size_t len);

/* Stop threads, then unmap whatever part of the region is still mapped (never
 * an address lp_unmap already gave back) and close the files. NULL is a no-op. */
void lp_close(lp_pager_t *p);

/* Counters for the benchmark harness. */
typedef struct {
    uint64_t faults;          /* fault messages handled (demand fills, duplicates and tripwires) */
    uint64_t prefetch_hits;   /* pages installed by prefetch, ahead of the model (#19) */
    uint64_t bytes_read;      /* bytes read from the file, demand and prefetch together */
    uint64_t prefetch_bytes;  /* of those, bytes read by prefetch */
    uint64_t late_faults;     /* faults on pages a prefetch was still reading */
    uint64_t evictions;       /* chunks evicted to stay under cfg.budget */
    uint64_t stall_ns;        /* time the model thread waited on a fault */
    uint64_t peak_resident;   /* most bytes of the region resident at once */
    uint64_t layer_entries;   /* layer entries seen by the tripwires (#18) */
    uint64_t passes;          /* entries into layer 0: one per forward pass */
} lp_stats_t;
void lp_get_stats(const lp_pager_t *p, lp_stats_t *out);

/* Which layer the model is in (#18). Units are the transformer layers
 * 0 .. n-1, then n for the output tensors (output_norm, output), where
 * n = lp_n_layers(). A tripwire page inside each unit's first weight
 * (blk.N.attn_norm.weight, output_norm.weight) faults when the model starts
 * the unit, and is re-armed when the next unit starts. */
int lp_n_layers(const lp_pager_t *p);
int lp_current_layer(const lp_pager_t *p);   /* -1 before the first entry */

typedef struct {
    uint64_t t_ns;   /* CLOCK_MONOTONIC */
    int unit;        /* layer, or lp_n_layers() for the output tensors */
} lp_layer_event_t;

/* Copy up to `max` of the first layer entries (in order) into `out`, and
 * return how many were copied. The pager keeps the first 65536 entries. */
size_t lp_layer_log(const lp_pager_t *p, lp_layer_event_t *out, size_t max);

#endif
