/*
 * mmap_trace.c - LD_PRELOAD tracer for how a program maps the GGUF file.
 *
 * Logs (to stderr, prefixed "[trace]") every mmap/mmap64, munmap, madvise,
 * posix_madvise and posix_fadvise call that involves the file named by
 * $TRACE_GGUF or its mapping. Offsets are relative to the start of the
 * mapping, so they line up with file offsets. Used for #13 to see exactly
 * which calls the LayerPager shim has to handle.
 *
 * Usage:
 *   make build/mmap_trace.so
 *   TRACE_GGUF=$(readlink -f models/<model>.gguf) LD_PRELOAD=$PWD/build/mmap_trace.so \
 *       third_party/llama.cpp/build/bin/llama-completion -m models/<model>.gguf ... 2>&1 | grep '^\[trace\]'
 *
 * The file is matched by device and inode, so symlinked paths still match.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>

static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
static void *(*real_mmap64)(void *, size_t, int, int, int, off_t);
static int (*real_munmap)(void *, size_t);
static int (*real_madvise)(void *, size_t, int);
static int (*real_posix_madvise)(void *, size_t, int);
static int (*real_posix_fadvise)(int, off_t, off_t, int);

static dev_t g_dev;
static ino_t g_ino;
static int g_have;
static char *g_base;     /* most recent mapping of the GGUF file */
static size_t g_len;

__attribute__((constructor)) static void init(void) {
    real_mmap = dlsym(RTLD_NEXT, "mmap");
    real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
    real_munmap = dlsym(RTLD_NEXT, "munmap");
    real_madvise = dlsym(RTLD_NEXT, "madvise");
    real_posix_madvise = dlsym(RTLD_NEXT, "posix_madvise");
    real_posix_fadvise = dlsym(RTLD_NEXT, "posix_fadvise");
    const char *p = getenv("TRACE_GGUF");
    struct stat st;
    if (p && stat(p, &st) == 0) { g_dev = st.st_dev; g_ino = st.st_ino; g_have = 1; }
    fprintf(stderr, "[trace] loaded, gguf %s\n", g_have ? p : "(TRACE_GGUF not set or not found)");
}

static int is_gguf_fd(int fd) {
    struct stat st;
    return g_have && fd >= 0 && fstat(fd, &st) == 0 && st.st_dev == g_dev && st.st_ino == g_ino;
}

static int in_region(const void *a, size_t len) {
    const char *c = a;
    return g_base && c < g_base + g_len && c + len > g_base;
}

static void *do_mmap(const char *which, void *(*real)(void *, size_t, int, int, int, off_t),
                     void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    void *r = real(addr, len, prot, flags, fd, off);
    if (is_gguf_fd(fd) && r != MAP_FAILED) {
        g_base = r;
        g_len = len;
        fprintf(stderr, "[trace] %s(len=%zu prot=0x%x flags=0x%x%s%s off=%lld) = %p\n", which, len, prot,
                flags, (flags & MAP_SHARED) ? " SHARED" : "", (flags & MAP_POPULATE) ? " POPULATE" : "",
                (long long)off, r);
    }
    return r;
}

void *mmap(void *a, size_t l, int p, int f, int fd, off_t o) {
    return do_mmap("mmap", real_mmap, a, l, p, f, fd, o);
}

void *mmap64(void *a, size_t l, int p, int f, int fd, off_t o) {
    return do_mmap("mmap64", real_mmap64, a, l, p, f, fd, o);
}

int munmap(void *a, size_t len) {
    if (in_region(a, len)) {
        ptrdiff_t off = (char *)a - g_base;
        fprintf(stderr, "[trace] munmap [%td, %td) len=%zu\n", off, off + (ptrdiff_t)len, len);
    }
    return real_munmap(a, len);
}

int madvise(void *a, size_t len, int adv) {
    if (in_region(a, len))
        fprintf(stderr, "[trace] madvise [%td, +%zu) advice=%d\n", (char *)a - g_base, len, adv);
    return real_madvise(a, len, adv);
}

int posix_madvise(void *a, size_t len, int adv) {
    if (in_region(a, len))
        fprintf(stderr, "[trace] posix_madvise [%td, +%zu) advice=%d\n", (char *)a - g_base, len, adv);
    return real_posix_madvise(a, len, adv);
}

int posix_fadvise(int fd, off_t off, off_t len, int adv) {
    if (is_gguf_fd(fd))
        fprintf(stderr, "[trace] posix_fadvise(off=%lld len=%lld advice=%d)\n", (long long)off, (long long)len, adv);
    return real_posix_fadvise(fd, off, len, adv);
}
