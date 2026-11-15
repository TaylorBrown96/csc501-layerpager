/*
 * madvise_shim.c - Baseline 2 (#8): plain mmap llama.cpp plus madvise hints.
 *
 * Built into build/libmadvise_shim.so and loaded with LD_PRELOAD. llama.cpp
 * maps the model as usual: page cache, kernel readahead and reclaim. The shim
 * only adds hints to that mapping:
 *   - madvise(MADV_SEQUENTIAL) on the whole mapping: aggressive readahead on
 *     faults, and the kernel doesn't count these pages as recently used when
 *     reclaiming, so weights already used go first
 *   - madvise(MADV_WILLNEED) on the whole file once, right after the mmap
 *     (MA_WILLNEED=file, the default), or on the next layer each time the
 *     model enters a layer (MA_WILLNEED=layer)
 * llama.cpp's own calls (MAP_POPULATE, its whole-file POSIX_MADV_WILLNEED,
 * munmap) pass through unchanged, so with MA_MODEL unset this is baseline 1.
 *
 * Why the whole file once and not per layer (docs/design.md, "Baseline 2"):
 * we measured both under the 25/50/75% caps (results/madvise_modes.csv).
 * Per-layer WILLNEED was never faster than MADV_SEQUENTIAL alone, was ~18%
 * slower at 25% (layers fetched ahead are evicted before use, so it reads
 * ~10 GiB more), and went 1-2 pages over memory.max. MADV_SEQUENTIAL is what
 * makes this baseline 1.5-1.7x faster than plain mmap. The layer mode stays
 * here so the comparison can be rerun.
 *
 * Layer mode tracks layers with the same units and tripwire pages as
 * LayerPager (#18):
 * units 0..n_layers-1 are the layers, unit n_layers is the output tensors, and
 * each unit's tripwire is the page wholly inside its first weight
 * (blk.N.attn_norm.weight / output_norm.weight). There is no userfaultfd here,
 * so a tripwire is armed with mprotect(PROT_NONE). The first read of it raises
 * SIGSEGV. The handler makes the page readable again, records "entered unit
 * N" and wakes a helper thread, which:
 *   - re-arms the tripwires of the units entered before
 *   - calls madvise(MADV_WILLNEED) on every extent of units N+1..N+MA_DEPTH
 *     (wrapping from the output tensors back to layer 0 for the next token)
 * The WILLNEED reads run on the helper thread, not on llama.cpp's threads.
 *
 * Environment:
 *   MA_MODEL       the GGUF file (matched by device and inode). Unset = do nothing.
 *   MA_SEQUENTIAL  1 (default) or 0: MADV_SEQUENTIAL on the mapping
 *   MA_WILLNEED    file (default), layer, or off
 *   MA_DEPTH       units ahead to WILLNEED in layer mode (default 1)
 *
 * Usage:
 *   LD_PRELOAD=$PWD/build/libmadvise_shim.so MA_MODEL=models/<model>.gguf \
 *     third_party/llama.cpp/build/bin/llama-completion -m models/<model>.gguf --load-mode mmap ...
 *
 * At exit (or when llama.cpp unmaps the model) it prints one stats line on
 * stderr, starting with "madvise_shim:".
 */
#define _GNU_SOURCE
#include "lp_gguf.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define PG 4096ULL
#define NO_TRIP UINT64_MAX

enum { WN_OFF, WN_FILE, WN_LAYER };
static const char *const wn_name[] = {"off", "file", "layer"};

static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
static void *(*real_mmap64)(void *, size_t, int, int, int, off_t);
static int (*real_munmap)(void *, size_t);
static int (*real_madvise)(void *, size_t, int);

/* Settings */
static const char *model_path;
static dev_t model_dev;
static ino_t model_ino;
static off_t model_size;
static int opt_seq = 1, opt_willneed = WN_FILE, opt_depth = 1;

/* The model: per-unit extents (page-rounded file ranges) and tripwire pages */
typedef struct { uint64_t off, len; } ext_t;
static int n_layers, n_units;
static ext_t *ext;          /* all extents, grouped by unit */
static int *unit_first;     /* unit u's extents: ext[unit_first[u] .. unit_first[u+1]) */
static uint64_t *trip;      /* tripwire page offset per unit, or NO_TRIP */

/* The mapping we watch */
static char *rbase;
static size_t rlen;
static atomic_int active;            /* tripwires armed and the helper running */
static atomic_int cur = -1;          /* unit entered last */
static atomic_uchar *tripped;        /* tripwire fired and not re-armed yet */
static struct sigaction old_segv;
static sem_t wake;
static pthread_t helper;
static int helper_started;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;   /* helper work vs. munmap */

/* Stats */
static atomic_ullong st_trips;       /* SIGSEGVs on a tripwire (all threads) */
static unsigned long long st_entries, st_calls, st_bytes, st_fail;
static int stats_done;

static int tensor_unit(const lp_tensor_t *t) {
    if (t->layer >= 0 && t->layer < n_layers) return t->layer;
    if (strncmp(t->name, "output", 6) == 0) return n_layers;   /* output.weight, output_norm.weight */
    return -1;                                                 /* token_embd: a few rows per token */
}

/* Read the tensor table and build the extents and tripwires. Returns 0 or -1. */
static int load_layout(void) {
    lp_tensor_t *t;
    size_t n;
    int rc = lp_gguf_read(model_path, &t, &n, &n_layers);
    if (rc != 0 || n_layers <= 0) {
        fprintf(stderr, "madvise_shim: can't read the tensor table of %s: %s\n", model_path,
                rc ? strerror(-rc) : "no layers");
        if (rc == 0) lp_gguf_free(t, n);
        return -1;
    }
    n_units = n_layers + 1;
    ext = calloc(n, sizeof *ext);
    unit_first = calloc((size_t)n_units + 1, sizeof *unit_first);
    trip = malloc((size_t)n_units * sizeof *trip);
    tripped = calloc((size_t)n_units, sizeof *tripped);
    if (!ext || !unit_first || !trip || !tripped) {
        lp_gguf_free(t, n);
        return -1;
    }

    /* Tensors are sorted by offset, so a unit's file-adjacent tensors merge
     * into one extent. Edges are rounded out to whole pages (#5: no layer edge
     * is page-aligned). */
    int k = 0;
    for (int u = 0; u < n_units; u++) {
        unit_first[u] = k;
        for (size_t i = 0; i < n; i++) {
            if (tensor_unit(&t[i]) != u) continue;
            uint64_t lo = t[i].off & ~(PG - 1), hi = (t[i].off + t[i].size + PG - 1) & ~(PG - 1);
            if (k > unit_first[u] && lo <= ext[k - 1].off + ext[k - 1].len)
                ext[k - 1].len = (hi > ext[k - 1].off + ext[k - 1].len ? hi : ext[k - 1].off + ext[k - 1].len) - ext[k - 1].off;
            else
                ext[k++] = (ext_t){lo, hi - lo};
        }
    }
    unit_first[n_units] = k;

    /* Tripwire: the first page wholly inside the unit's first weight (#18). */
    for (int u = 0; u < n_units; u++) {
        char name[64];
        if (u < n_layers) snprintf(name, sizeof name, "blk.%d.attn_norm.weight", u);
        else snprintf(name, sizeof name, "output_norm.weight");
        const lp_tensor_t *w = lp_gguf_find(t, n, name);
        uint64_t pg = w ? (w->off + PG - 1) & ~(PG - 1) : 0;
        trip[u] = w && pg + PG <= w->off + w->size && pg + PG <= (uint64_t)model_size ? pg : NO_TRIP;
    }
    lp_gguf_free(t, n);
    return 0;
}

__attribute__((constructor)) static void shim_init(void) {
    real_mmap = dlsym(RTLD_NEXT, "mmap");
    real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
    real_munmap = dlsym(RTLD_NEXT, "munmap");
    real_madvise = dlsym(RTLD_NEXT, "madvise");

    model_path = getenv("MA_MODEL");
    struct stat st;
    if (!model_path || !*model_path || stat(model_path, &st) != 0) {
        fprintf(stderr, "madvise_shim: MA_MODEL is %s; no hints (this is plain mmap)\n",
                model_path && *model_path ? "not a readable file" : "not set");
        model_path = NULL;
        return;
    }
    model_dev = st.st_dev;
    model_ino = st.st_ino;
    model_size = st.st_size;

    const char *s = getenv("MA_SEQUENTIAL"), *w = getenv("MA_WILLNEED"), *d = getenv("MA_DEPTH");
    if (s && *s) opt_seq = strcmp(s, "0") != 0;
    if (w && *w) {
        if (strcmp(w, "off") == 0) opt_willneed = WN_OFF;
        else if (strcmp(w, "file") == 0) opt_willneed = WN_FILE;
        else if (strcmp(w, "layer") == 0) opt_willneed = WN_LAYER;
        else fprintf(stderr, "madvise_shim: unknown MA_WILLNEED=%s, using file\n", w);
    }
    if (d && *d) opt_depth = atoi(d);
    if (opt_depth < 1) opt_depth = 1;

    if (opt_willneed == WN_LAYER && load_layout() != 0) {
        fprintf(stderr, "madvise_shim: falling back to MA_WILLNEED=off\n");
        opt_willneed = WN_OFF;
    }
}

static void print_stats(void) {
    if (stats_done) return;
    stats_done = 1;
    fprintf(stderr,
            "madvise_shim: seq=%d willneed=%s depth=%d trips=%llu unit_entries=%llu "
            "willneed_calls=%llu willneed=%.1f MiB failed=%llu\n",
            opt_seq, wn_name[opt_willneed], opt_depth, (unsigned long long)atomic_load(&st_trips), st_entries,
            st_calls, st_bytes / 1048576.0, st_fail);
}

/* ---- Layer tracking ---- */

static void advise(uint64_t off, uint64_t len) {
    if (off >= rlen) return;
    if (off + len > rlen) len = rlen - off;
    st_calls++;
    st_bytes += len;
    if (real_madvise(rbase + off, len, MADV_WILLNEED) != 0) st_fail++;
}

static void *helper_main(void *arg) {
    (void)arg;
    int last = -1;
    for (;;) {
        while (sem_wait(&wake) != 0 && errno == EINTR) {}
        pthread_mutex_lock(&mu);
        if (!atomic_load(&active)) {
            pthread_mutex_unlock(&mu);
            return NULL;
        }
        int c = atomic_load(&cur);
        /* Re-arm the other units' tripwires. Clear the flag before arming,
         * so a fault right after mprotect sees 0 and reports itself. */
        for (int u = 0; u < n_units; u++) {
            if (u == c || !atomic_load(&tripped[u])) continue;
            atomic_store(&tripped[u], 0);
            mprotect(rbase + trip[u], PG, PROT_NONE);
        }
        if (c >= 0 && c != last) {
            st_entries++;
            for (int d = 1; d <= opt_depth && d < n_units; d++) {
                int u = (c + d) % n_units;
                for (int e = unit_first[u]; e < unit_first[u + 1]; e++) advise(ext[e].off, ext[e].len);
            }
            last = c;
        }
        pthread_mutex_unlock(&mu);
    }
}

static int trip_unit(uint64_t pg) {
    for (int u = 0; u < n_units; u++)
        if (trip[u] == pg) return u;
    return -1;
}

static void on_segv(int sig, siginfo_t *si, void *uc) {
    char *a = si->si_addr;
    if (atomic_load(&active) && a >= rbase && a < rbase + rlen) {
        int u = trip_unit((uint64_t)(a - rbase) & ~(PG - 1));
        if (u >= 0) {
            int saved = errno;
            mprotect(rbase + trip[u], PG, PROT_READ);   /* the read is retried on return */
            atomic_fetch_add(&st_trips, 1);
            if (!atomic_exchange(&tripped[u], 1)) {      /* first thread into this unit */
                atomic_store(&cur, u);
                sem_post(&wake);
            }
            errno = saved;
            return;
        }
    }
    /* Not ours: hand it to whoever was there before (default: crash). */
    if (old_segv.sa_flags & SA_SIGINFO) {
        old_segv.sa_sigaction(sig, si, uc);
    } else if (old_segv.sa_handler == SIG_DFL || old_segv.sa_handler == SIG_IGN) {
        struct sigaction dfl = {.sa_handler = SIG_DFL};
        sigaction(sig, &dfl, NULL);   /* the fault repeats and kills the process */
    } else {
        old_segv.sa_handler(sig);
    }
}

static void start_tracking(void) {
    struct sigaction sa = {.sa_sigaction = on_segv, .sa_flags = SA_SIGINFO | SA_RESTART};
    sigemptyset(&sa.sa_mask);
    if (sem_init(&wake, 0, 0) != 0 || sigaction(SIGSEGV, &sa, &old_segv) != 0) {
        fprintf(stderr, "madvise_shim: can't set up layer tracking: %s\n", strerror(errno));
        opt_willneed = WN_OFF;
        return;
    }
    atomic_store(&active, 1);
    if (pthread_create(&helper, NULL, helper_main, NULL) != 0) {
        atomic_store(&active, 0);
        sigaction(SIGSEGV, &old_segv, NULL);
        fprintf(stderr, "madvise_shim: can't start the helper thread\n");
        opt_willneed = WN_OFF;
        return;
    }
    helper_started = 1;
    int armed = 0;
    for (int u = 0; u < n_units; u++)
        if (trip[u] != NO_TRIP && trip[u] + PG <= rlen && mprotect(rbase + trip[u], PG, PROT_NONE) == 0) armed++;
        else trip[u] = NO_TRIP;
    fprintf(stderr, "madvise_shim: %d of %d tripwires armed\n", armed, n_units);
}

static void stop_tracking(void) {
    pthread_mutex_lock(&mu);
    int was = atomic_exchange(&active, 0);
    pthread_mutex_unlock(&mu);
    if (!was) return;
    sem_post(&wake);
    if (helper_started) pthread_join(helper, NULL);
    helper_started = 0;
    print_stats();
}

__attribute__((destructor)) static void shim_fini(void) {
    if (rbase) print_stats();   /* exiting without unmapping */
}

/* ---- Interposed calls ---- */

static int is_model_fd(int fd) {
    struct stat st;
    return model_path && fd >= 0 && fstat(fd, &st) == 0 && st.st_dev == model_dev && st.st_ino == model_ino;
}

static void *shim_mmap(void *(*real)(void *, size_t, int, int, int, off_t),
                       void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    void *p = real(addr, len, prot, flags, fd, off);
    /* Only llama.cpp's mapping of the whole model, read-only, at offset 0. */
    if (p == MAP_FAILED || rbase || !is_model_fd(fd) || addr || off != 0 || (prot & PROT_WRITE) ||
        len != (size_t)model_size)
        return p;

    rbase = p;
    rlen = len;
    if (opt_seq && real_madvise(p, len, MADV_SEQUENTIAL) != 0)
        fprintf(stderr, "madvise_shim: MADV_SEQUENTIAL failed: %s\n", strerror(errno));
    if (opt_willneed == WN_FILE) {
        st_calls++;
        st_bytes += len;
        if (real_madvise(p, len, MADV_WILLNEED) != 0) st_fail++;
    }
    fprintf(stderr, "madvise_shim: %s (%zu bytes): seq=%d willneed=%s depth=%d\n", model_path, len, opt_seq,
            wn_name[opt_willneed], opt_depth);
    if (opt_willneed == WN_LAYER) start_tracking();
    return p;
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    return shim_mmap(real_mmap, addr, len, prot, flags, fd, off);
}

void *mmap64(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    return shim_mmap(real_mmap64, addr, len, prot, flags, fd, off);
}

int munmap(void *addr, size_t len) {
    char *lo = addr, *hi = lo + len;
    if (rbase && lo < rbase + rlen && hi > rbase) {
        /* llama.cpp unmaps the header first (no tripwires in it), then the
         * rest. Stop before any tripwire page goes away, so the helper never
         * touches an address that could be reused. */
        int hits_trip = opt_willneed != WN_LAYER;
        for (int u = 0; !hits_trip && u < n_units; u++)
            hits_trip = trip[u] != NO_TRIP && rbase + trip[u] < hi && rbase + trip[u] + PG > lo;
        if (hits_trip || (lo <= rbase && hi >= rbase + rlen)) {
            stop_tracking();
            print_stats();
            rbase = NULL;
        }
    }
    return real_munmap(addr, len);
}
