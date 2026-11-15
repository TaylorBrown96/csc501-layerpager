/*
 * lp_io.c - O_DIRECT reader for the weight file (#16). See lp_io.h.
 */
#define _GNU_SOURCE
#include "lp_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define ALIGN_DOWN(x) ((x) & ~(uint64_t)(LP_IO_ALIGN - 1))
#define ALIGN_UP(x) ALIGN_DOWN((x) + LP_IO_ALIGN - 1)
#define IS_ALIGNED(x) (((uint64_t)(x) & (LP_IO_ALIGN - 1)) == 0)

int lp_io_open(lp_io_t *io, const char *path) {
    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) return -errno;
    struct stat st;
    if (fstat(fd, &st) < 0) {
        int err = -errno;
        close(fd);
        return err;
    }
    io->fd = fd;
    io->size = (uint64_t)st.st_size;
    return 0;
}

void lp_io_close(lp_io_t *io) {
    if (io->fd >= 0) close(io->fd);
    io->fd = -1;
}

void *lp_io_alloc(size_t len) {
    void *p = NULL;
    if (posix_memalign(&p, LP_IO_ALIGN, ALIGN_UP(len ? len : 1)) != 0) return NULL;
    return p;
}

void lp_io_free(void *buf) { free(buf); }

/* Aligned pread of up to `len` bytes at `off` into `buf`, retrying partial
 * reads. Stops early only at end of file; *got is the number of bytes read. */
static int pread_aligned(const lp_io_t *io, void *buf, size_t len, uint64_t off, size_t *got) {
    size_t done = 0;
    while (done < len && off + done < io->size) {
        ssize_t n = pread(io->fd, (char *)buf + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) break;   /* end of file */
        done += (size_t)n;
        /* O_DIRECT only allows a short read at the end of the file; anywhere
         * else the next pread would start unaligned. */
        if (!IS_ALIGNED(done) && off + done < io->size) return -EIO;
    }
    *got = done;
    return 0;
}

int lp_io_read(const lp_io_t *io, uint64_t off, size_t len, void *dst, void *bounce, size_t bounce_len) {
    char *out = dst;
    size_t got;

    if (len == 0) return 0;

    if (IS_ALIGNED(off) && IS_ALIGNED(len) && IS_ALIGNED((uintptr_t)dst)) {
        int rc = pread_aligned(io, out, len, off, &got);
        if (rc) return rc;
        memset(out + got, 0, len - got);   /* past end of file */
        return 0;
    }

    if (!bounce || bounce_len < 2 * LP_IO_ALIGN || !IS_ALIGNED(bounce_len) || !IS_ALIGNED((uintptr_t)bounce))
        return -EINVAL;

    while (len > 0) {
        uint64_t start = ALIGN_DOWN(off);
        size_t lead = (size_t)(off - start);          /* bytes before `off` in the first block */
        size_t want = (size_t)ALIGN_UP(lead + len);   /* aligned read that covers the request */
        if (want > bounce_len) want = bounce_len;
        size_t take = want - lead;                    /* requested bytes this pass delivers */
        if (take > len) take = len;

        int rc = pread_aligned(io, bounce, want, start, &got);
        if (rc) return rc;
        size_t have = got > lead ? got - lead : 0;    /* real file bytes available for the slice */
        if (have > take) have = take;
        memcpy(out, (char *)bounce + lead, have);
        memset(out + have, 0, take - have);           /* past end of file */

        out += take;
        off += take;
        len -= take;
    }
    return 0;
}
