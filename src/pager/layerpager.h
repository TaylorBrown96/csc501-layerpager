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
} lp_config_t;

/* Default io_chunk (#16), from the fio numbers in docs/experiment-plan.md (#12):
 * one thread reads about 7.1 GB/s with 4 MiB O_DIRECT reads but only 2.8 GB/s
 * with 1 MiB, and needing fewer loader threads leaves more of the 4 vCPUs to
 * llama.cpp. Must be a multiple of the page size. #21 tunes it per limit. */
#define LP_DEFAULT_IO_CHUNK (4u << 20)

typedef struct lp_pager lp_pager_t;

/* Open the model file, build the region, register it with userfaultfd,
 * and start the fault handler + prefetch threads. Returns the base address
 * that should replace llama.cpp's mmap of the weight file. */
lp_pager_t *lp_open(const char *gguf_path, const lp_range_t *ranges, size_t n_ranges,
                    const lp_config_t *cfg, void **base_out, size_t *len_out);

/* Stop threads, unregister, unmap. */
void lp_close(lp_pager_t *p);

/* Counters for the benchmark harness. */
typedef struct {
    uint64_t faults, prefetch_hits, bytes_read, evictions;
    uint64_t stall_ns;   /* time the model thread waited on a fault */
} lp_stats_t;
void lp_get_stats(const lp_pager_t *p, lp_stats_t *out);

#endif
