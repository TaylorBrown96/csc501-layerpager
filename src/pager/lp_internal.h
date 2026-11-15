/*
 * lp_internal.h - LayerPager internals, shared by the library's source files
 * and its white-box tests. Not part of the public interface (layerpager.h).
 */
#ifndef LP_INTERNAL_H
#define LP_INTERNAL_H

#include "layerpager.h"
#include "lp_io.h"

#include <stdint.h>

#define LP_PAGE 4096u

/* Per-page flags in lp_pager.page_state. */
#define LP_PG_GONE 0x80   /* llama.cpp unmapped this page (lp_unmap): never touch it again */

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
};

#endif
