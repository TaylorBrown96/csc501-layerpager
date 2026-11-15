/*
 * lp_shim.c - the LD_PRELOAD shim that puts LayerPager under llama.cpp (#13, #17).
 *
 * Built with the rest of the pager into build/liblayerpager.so. llama.cpp maps
 * the model file once (whole file, PROT_READ, MAP_SHARED|MAP_POPULATE), gives
 * hints with posix_madvise, and later unmaps the header and then the rest (see
 * docs/design.md, "Hooking into llama.cpp"). The shim:
 *   - replaces that mmap with lp_open()'s region (MAP_POPULATE is dropped)
 *   - ignores madvise/posix_madvise calls on the region: the pager decides
 *     what is resident
 *   - hands munmaps inside the region to lp_unmap(), and closes the pager
 *     (printing its stats) once all of the region is gone
 * Every other call goes straight to libc.
 *
 * Environment:
 *   LP_MODEL     the GGUF file to serve (required; matched by device and inode)
 *   LP_BUDGET    most bytes resident at once: 900M, 1.5G, 50% (of the file), ...
 *                Unset or 0 = no limit.
 *   LP_IO_CHUNK  bytes per fill (default 4M; a multiple of 4K)
 *   LP_TRIPWIRES 0 = don't track which layer the model is in (#18; on by default)
 *   LP_IO_THREADS prefetch worker threads (#19; default 2, 0 = no prefetch)
 *   LP_PREFETCH_DEPTH streamed layers to prefetch ahead (default 2, budget allowing)
 *   LP_TRACE     file to write the layer-entry log to at the end, as CSV
 *                (t_ms,unit; unit n_layers = the output tensors)
 *
 * Usage:
 *   LD_PRELOAD=$PWD/build/liblayerpager.so LP_MODEL=models/<model>.gguf LP_BUDGET=900M \
 *     third_party/llama.cpp/build/bin/llama-completion -m models/<model>.gguf --load-mode mmap ...
 *
 * If lp_open fails, the mmap fails (and llama.cpp reports it) rather than
 * quietly falling back to a plain mmap, which would make a "LayerPager" run
 * secretly measure the baseline.
 */
#define _GNU_SOURCE
#include "lp_internal.h"

#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
static void *(*real_mmap64)(void *, size_t, int, int, int, off_t);
static int (*real_munmap)(void *, size_t);
static int (*real_madvise)(void *, size_t, int);
static int (*real_posix_madvise)(void *, size_t, int);

static const char *model_path;
static dev_t model_dev;
static ino_t model_ino;
static off_t model_size;
static lp_config_t cfg;
static const char *trace_path;

static lp_pager_t *pager;   /* the one region we serve */
static char *rbase;
static size_t rlen;

/* "900M", "1.5G", "4096", or "50%" (of the model file). Returns 0 on error. */
static size_t parse_size(const char *s, off_t pct_of) {
    char *end;
    double v = strtod(s, &end);
    if (end == s || v < 0) return 0;
    switch (*end) {
    case '%': return (size_t)(v / 100.0 * (double)pct_of);
    case 'k': case 'K': v *= 1024.0; break;
    case 'm': case 'M': v *= 1024.0 * 1024; break;
    case 'g': case 'G': v *= 1024.0 * 1024 * 1024; break;
    case '\0': break;
    default: return 0;
    }
    return (size_t)v;
}

__attribute__((constructor)) static void shim_init(void) {
    real_mmap = dlsym(RTLD_NEXT, "mmap");
    real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
    real_munmap = dlsym(RTLD_NEXT, "munmap");
    real_madvise = dlsym(RTLD_NEXT, "madvise");
    real_posix_madvise = dlsym(RTLD_NEXT, "posix_madvise");

    model_path = getenv("LP_MODEL");
    struct stat st;
    if (!model_path || stat(model_path, &st) != 0) {
        fprintf(stderr, "layerpager: LP_MODEL is %s; not paging anything\n",
                model_path ? "not a readable file" : "not set");
        model_path = NULL;
        return;
    }
    model_dev = st.st_dev;
    model_ino = st.st_ino;
    model_size = st.st_size;

    const char *b = getenv("LP_BUDGET"), *c = getenv("LP_IO_CHUNK"), *tw = getenv("LP_TRIPWIRES");
    if (tw && strcmp(tw, "0") == 0) cfg.no_tripwires = 1;
    const char *th = getenv("LP_IO_THREADS"), *pd = getenv("LP_PREFETCH_DEPTH");
    if (th && *th) {
        cfg.io_threads = atoi(th);
        if (cfg.io_threads <= 0) cfg.no_prefetch = 1;
    }
    if (pd && *pd) cfg.prefetch_depth = atoi(pd);
    trace_path = getenv("LP_TRACE");
    if (b && *b) cfg.budget = parse_size(b, model_size);
    if (c && *c) cfg.io_chunk = parse_size(c, model_size);
    if ((b && *b && !cfg.budget && strcmp(b, "0") != 0) || (c && *c && !cfg.io_chunk))
        fprintf(stderr, "layerpager: couldn't parse LP_BUDGET=%s / LP_IO_CHUNK=%s\n", b ? b : "", c ? c : "");
}

static void write_trace(void) {
    if (!trace_path || !*trace_path) return;
    FILE *f = fopen(trace_path, "w");
    lp_layer_event_t *ev = malloc(LP_LOG_MAX * sizeof *ev);
    if (!f || !ev) {
        fprintf(stderr, "layerpager: can't write LP_TRACE=%s: %s\n", trace_path, strerror(errno));
        if (f) fclose(f);
        free(ev);
        return;
    }
    size_t n = lp_layer_log(pager, ev, LP_LOG_MAX);
    fprintf(f, "t_ms,unit\n");
    for (size_t i = 0; i < n; i++) fprintf(f, "%.3f,%d\n", (double)(ev[i].t_ns - ev[0].t_ns) / 1e6, ev[i].unit);
    fclose(f);
    free(ev);
}

static void print_stats(void) {
    lp_stats_t s;
    lp_get_stats(pager, &s);
    fprintf(stderr,
            "layerpager: faults=%llu read=%.1f MiB (prefetch %.1f MiB) late=%llu stall=%.1f ms evictions=%llu "
            "peak_resident=%.1f MiB passes=%llu layer_entries=%llu\n",
            (unsigned long long)s.faults, s.bytes_read / 1048576.0, s.prefetch_bytes / 1048576.0,
            (unsigned long long)s.late_faults, s.stall_ns / 1e6, (unsigned long long)s.evictions,
            s.peak_resident / 1048576.0, (unsigned long long)s.passes, (unsigned long long)s.layer_entries);
    write_trace();
}

__attribute__((destructor)) static void shim_fini(void) {
    if (pager) print_stats();   /* the process is exiting without unmapping */
}

static int is_model_fd(int fd) {
    struct stat st;
    return model_path && fd >= 0 && fstat(fd, &st) == 0 && st.st_dev == model_dev && st.st_ino == model_ino;
}

static void *shim_mmap(void *(*real)(void *, size_t, int, int, int, off_t),
                       void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    /* Only llama.cpp's mapping of the whole model, read-only, at offset 0. */
    if (pager || !is_model_fd(fd) || addr || off != 0 || (prot & PROT_WRITE) || len != (size_t)model_size)
        return real(addr, len, prot, flags, fd, off);

    void *base;
    size_t flen;
    pager = lp_open(model_path, NULL, 0, &cfg, &base, &flen);
    if (!pager) {
        int err = errno;
        fprintf(stderr, "layerpager: lp_open(%s) failed: %s\n", model_path, strerror(err));
        errno = err;
        return MAP_FAILED;
    }
    rbase = base;
    rlen = pager->len;
    char budget[32] = "none";
    if (cfg.budget) snprintf(budget, sizeof budget, "%.1f MiB", cfg.budget / 1048576.0);
    fprintf(stderr, "layerpager: serving %s (%zu bytes), budget %s, chunk %zu KiB\n", model_path, flen, budget,
            pager->cfg.io_chunk / 1024);
    if (pager->policy)
        fprintf(stderr, "layerpager: resident set: output%s + %d of %d layers pinned (%.1f MiB), the rest streamed\n",
                pager->unit_pinned[pager->n_layers] ? "" : " (not pinned)", pager->n_pinned_layers, pager->n_layers,
                pager->pinned_bytes / 1048576.0);
    return base;
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    return shim_mmap(real_mmap, addr, len, prot, flags, fd, off);
}

void *mmap64(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    return shim_mmap(real_mmap64, addr, len, prot, flags, fd, off);
}

static int in_region(const void *a, size_t len) {
    const char *c = a;
    return pager && c < rbase + rlen && c + len > rbase;
}

int munmap(void *addr, size_t len) {
    if (!in_region(addr, len)) return real_munmap(addr, len);
    char *lo = addr, *hi = lo + len;
    int rc = 0;
    /* Parts outside the region (llama.cpp never does this) go to libc. */
    if (lo < rbase && real_munmap(lo, (size_t)(rbase - lo)) != 0) rc = -errno;
    if (hi > rbase + rlen && real_munmap(rbase + rlen, (size_t)(hi - (rbase + rlen))) != 0) rc = -errno;
    int r = lp_unmap(pager, addr, len);
    if (r) rc = r;
    if (atomic_load(&pager->gone_pages) == pager->n_pages) {   /* llama.cpp is done with the model */
        print_stats();
        lp_close(pager);
        pager = NULL;
    }
    if (rc) { errno = -rc; return -1; }
    return 0;
}

int madvise(void *addr, size_t len, int advice) {
    if (in_region(addr, len)) return 0;   /* the pager decides what is resident */
    return real_madvise(addr, len, advice);
}

int posix_madvise(void *addr, size_t len, int advice) {
    if (in_region(addr, len)) return 0;
    return real_posix_madvise(addr, len, advice);
}
