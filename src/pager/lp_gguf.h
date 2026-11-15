/*
 * lp_gguf.h - read a GGUF file's tensor table (internal to LayerPager, #18).
 *
 * The same layout as scripts/analysis/gguf_layers.py: absolute file offsets,
 * sorted by offset, each tensor's size being the distance to the next one
 * (the last one runs to the end of the file).
 */
#ifndef LP_GGUF_H
#define LP_GGUF_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *name;       /* e.g. "blk.0.attn_norm.weight" */
    int layer;        /* N for blk.N.*, -1 otherwise */
    uint32_t type;    /* ggml_type id */
    uint64_t off;     /* absolute file offset */
    uint64_t size;    /* bytes up to the next tensor (or end of file) */
} lp_tensor_t;

/* Read the tensor table of `path`. On success returns 0 and a malloc'ed
 * array (free it with lp_gguf_free) plus the count and the number of layers
 * (highest blk.N + 1). Returns -errno, or -EINVAL if it isn't a valid GGUF. */
int lp_gguf_read(const char *path, lp_tensor_t **tensors, size_t *n, int *n_layers);
void lp_gguf_free(lp_tensor_t *tensors, size_t n);

/* The tensor called `name`, or NULL. */
const lp_tensor_t *lp_gguf_find(const lp_tensor_t *tensors, size_t n, const char *name);

#endif
