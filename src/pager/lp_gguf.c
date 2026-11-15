/*
 * lp_gguf.c - read a GGUF file's tensor table (#18). See lp_gguf.h.
 *
 * GGUF layout: magic "GGUF", u32 version, u64 n_tensors, u64 n_kv, then n_kv
 * key/value pairs, then n_tensors tensor infos (name, n_dims, dims, type,
 * offset relative to the data section). The data section starts at the next
 * multiple of general.alignment (default 32) after the tensor infos.
 */
#define _GNU_SOURCE
#include "lp_gguf.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STRING, T_ARRAY, T_U64, T_I64, T_F64 };

static int rd(FILE *f, void *buf, size_t n) { return fread(buf, 1, n, f) == n ? 0 : -EINVAL; }

static int rd_u32(FILE *f, uint32_t *v) { return rd(f, v, sizeof *v); }
static int rd_u64(FILE *f, uint64_t *v) { return rd(f, v, sizeof *v); }

static int scalar_size(uint32_t type) {
    switch (type) {
    case T_U8: case T_I8: case T_BOOL: return 1;
    case T_U16: case T_I16: return 2;
    case T_U32: case T_I32: case T_F32: return 4;
    case T_U64: case T_I64: case T_F64: return 8;
    default: return 0;
    }
}

static int skip(FILE *f, uint64_t n) { return fseeko(f, (off_t)n, SEEK_CUR) == 0 ? 0 : -EINVAL; }

static int skip_value(FILE *f, uint32_t type, int depth) {
    uint64_t len;
    if (depth > 4) return -EINVAL;
    int sz = scalar_size(type);
    if (sz) return skip(f, (uint64_t)sz);
    if (type == T_STRING) return rd_u64(f, &len) ? -EINVAL : skip(f, len);
    if (type == T_ARRAY) {
        uint32_t et;
        uint64_t count;
        if (rd_u32(f, &et) || rd_u64(f, &count)) return -EINVAL;
        int esz = scalar_size(et);
        if (esz) return count > (1ull << 40) ? -EINVAL : skip(f, count * (uint64_t)esz);
        for (uint64_t i = 0; i < count; i++)
            if (skip_value(f, et, depth + 1)) return -EINVAL;
        return 0;
    }
    return -EINVAL;
}

static char *rd_string(FILE *f) {
    uint64_t len;
    if (rd_u64(f, &len) || len > 4096) return NULL;
    char *s = malloc(len + 1);
    if (!s || rd(f, s, len)) { free(s); return NULL; }
    s[len] = '\0';
    return s;
}

static int by_offset(const void *a, const void *b) {
    const lp_tensor_t *x = a, *y = b;
    return x->off < y->off ? -1 : x->off > y->off;
}

void lp_gguf_free(lp_tensor_t *t, size_t n) {
    if (!t) return;
    for (size_t i = 0; i < n; i++) free(t[i].name);
    free(t);
}

int lp_gguf_read(const char *path, lp_tensor_t **out, size_t *n_out, int *n_layers) {
    FILE *f = fopen(path, "rbe");
    if (!f) return -errno;
    lp_tensor_t *t = NULL;
    uint64_t nt = 0, i = 0;
    int rc = -EINVAL;

    char magic[4];
    uint32_t version, align = 32;
    uint64_t nkv;
    if (rd(f, magic, 4) || memcmp(magic, "GGUF", 4) || rd_u32(f, &version) || version < 2 ||
        rd_u64(f, &nt) || rd_u64(f, &nkv) || nt == 0 || nt > 1000000)
        goto out;

    for (uint64_t k = 0; k < nkv; k++) {
        char *key = rd_string(f);
        uint32_t type;
        if (!key || rd_u32(f, &type)) { free(key); goto out; }
        int is_align = strcmp(key, "general.alignment") == 0;
        free(key);
        if (is_align && type == T_U32) {
            if (rd_u32(f, &align) || align == 0) goto out;
        } else if (skip_value(f, type, 0)) {
            goto out;
        }
    }

    t = calloc(nt, sizeof *t);
    if (!t) { rc = -ENOMEM; goto out; }
    for (i = 0; i < nt; i++) {
        uint32_t ndims;
        uint64_t rel;
        if (!(t[i].name = rd_string(f)) || rd_u32(f, &ndims) || ndims > 8 || skip(f, 8ull * ndims) ||
            rd_u32(f, &t[i].type) || rd_u64(f, &rel))
            goto out;
        t[i].off = rel;   /* relative for now */
        int layer;
        t[i].layer = sscanf(t[i].name, "blk.%d.", &layer) == 1 ? layer : -1;
    }

    off_t pos = ftello(f);
    struct stat st;
    if (pos < 0 || fstat(fileno(f), &st)) goto out;
    uint64_t data = ((uint64_t)pos + align - 1) / align * align;
    qsort(t, nt, sizeof *t, by_offset);
    int max_layer = -1;
    for (i = 0; i < nt; i++) {
        uint64_t next = i + 1 < nt ? data + t[i + 1].off : (uint64_t)st.st_size;
        t[i].off += data;
        if (next < t[i].off) goto out;
        t[i].size = next - t[i].off;
        if (t[i].layer > max_layer) max_layer = t[i].layer;
    }
    *out = t;
    *n_out = nt;
    *n_layers = max_layer + 1;
    t = NULL;
    rc = 0;
out:
    lp_gguf_free(t, nt);   /* calloc'ed, so names not read yet are NULL */
    fclose(f);
    return rc;
}

const lp_tensor_t *lp_gguf_find(const lp_tensor_t *t, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++)
        if (strcmp(t[i].name, name) == 0) return &t[i];
    return NULL;
}
