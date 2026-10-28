# LayerPager design notes

Living document. Update as decisions are made; link the issue that made each one.

## Open decisions
- [ ] How the pager hooks into llama.cpp: LD_PRELOAD shim on `mmap` of the .gguf,
      or a small patch to llama.cpp's mmap loader
- [ ] How the pager learns "model is now at layer i": first fault in layer i's
      byte range, or an explicit hook in the llama.cpp layer loop
- [ ] O_DIRECT alignment: read buffer and offsets must be aligned to the
      logical block size; layer edges usually aren't
- [ ] Prefetch depth (1 vs 2) as a function of the memory limit

## Fault path
1. Model thread touches a missing page in the registered region
2. Handler thread reads the uffd message, finds the layer for that address
3. If the page is already being prefetched, wait for it; else read it now
4. UFFDIO_COPY into place (or UFFDIO_CONTINUE / ZEROPAGE if we change modes)

## Prefetch and eviction
- Entering layer i: queue layer i+1 (and i+2 if budget allows)
- Evict layer i-1 with MADV_DONTNEED
- Embeddings / output tensors: decide pin vs. page
- Wrap around at the last layer back to layer 0 for the next token
