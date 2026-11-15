/*
 * lp_io.h - O_DIRECT reader for the weight file (internal to LayerPager, #16).
 *
 * O_DIRECT keeps the page cache from holding a hidden second copy of the
 * weights, which would make our memory numbers unfair. It requires the file
 * offset, the length and the buffer to be aligned. LP_IO_ALIGN is the page
 * size, which also covers the disk's logical block size (512 B on the VCL VM).
 */
#ifndef LP_IO_H
#define LP_IO_H

#include <stddef.h>
#include <stdint.h>

#define LP_IO_ALIGN 4096u

typedef struct {
    int      fd;     /* opened with O_DIRECT */
    uint64_t size;   /* file size in bytes */
} lp_io_t;

/* Open `path` for O_DIRECT reads. Returns 0, or -errno (-EINVAL usually means
 * the filesystem doesn't support O_DIRECT). */
int lp_io_open(lp_io_t *io, const char *path);
void lp_io_close(lp_io_t *io);

/* A buffer that O_DIRECT can read into: LP_IO_ALIGN-aligned, with the size
 * rounded up to a multiple of LP_IO_ALIGN. Free it with lp_io_free(). */
void *lp_io_alloc(size_t len);
void lp_io_free(void *buf);

/* Copy file bytes [off, off + len) into dst. Bytes past the end of the file
 * read as zero, as they do through a file mapping.
 *
 * Fast path: when off, len and dst are all LP_IO_ALIGN-aligned (which is how
 * the pager reads whole pages), the data is read straight into dst.
 * Otherwise the read is rounded out to aligned offsets, goes through `bounce`
 * (an lp_io_alloc'ed buffer of bounce_len bytes, a multiple of LP_IO_ALIGN and
 * at least 2 * LP_IO_ALIGN), and only the requested slice is copied to dst.
 * bounce may be NULL if every call uses the fast path.
 *
 * Returns 0 or -errno. Safe to call from several threads at once as long as
 * each thread uses its own bounce buffer. */
int lp_io_read(const lp_io_t *io, uint64_t off, size_t len, void *dst, void *bounce, size_t bounce_len);

#endif
