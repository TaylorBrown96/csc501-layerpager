# LayerPager design notes

Living document. Update as decisions are made; link the issue that made each one.

## Open decisions
- [ ] How the pager hooks into llama.cpp: LD_PRELOAD shim on `mmap` of the .gguf,
      or a small patch to llama.cpp's mmap loader
- [ ] How the pager learns "model is now at layer i": first fault in layer i's
      byte range, or an explicit hook in the llama.cpp layer loop
- [ ] O_DIRECT alignment: read buffer and offsets must be aligned to the
      logical block size; layer edges never are (see Layer map below)
- [ ] Prefetch depth (1 vs 2) as a function of the memory limit

## Layer map (#5)
`scripts/analysis/gguf_layers.py --csv` writes one row per extent (a run of
file-adjacent tensors from one unit), and `--tensor-csv` writes one row per
tensor. For our model: `results/layer_map_qwen2.5-3b.csv` and
`results/tensor_map_qwen2.5-3b.csv`.

- Layers are stored in name order, not layer order:
  `0 1 10..19 2 20 21(part 0) 3..9 21(part 1) 22..35`. Going to the next layer
  usually means jumping to another part of the file.
- **Layer 21 is split** into two extents. Nine tensors (29.3 MiB) come before
  layer 3, and `attn_norm`, `ffn_down` and `ffn_norm` (17.7 MiB) come after
  layer 9. A layer is a list of extents. Never use `[min start, max end)`: for
  layer 21 that span also covers layers 3-9.
- Layer sizes vary from 41.37 to 47.04 MiB (1591.4 MiB in total), so use each
  extent's own size, not a fixed layer size.
- No layer edge is page-aligned: 0 of 37 extent starts and 0 of 37 ends fall on
  a 4 KiB boundary. Each pair of extents next to each other in the file shares
  one page. Eviction must keep a shared edge page while the neighbour is still
  resident (#20). O_DIRECT reads have to be rounded out to whole pages (#16).
- `attn_norm.weight` (8 KiB, F32) is the first weight each layer uses (the qwen2
  graph in llama.cpp `src/models/qwen2.cpp`), and every layer has an extent
  that starts with it. That makes it a natural tripwire for "entered layer i"
  (#18).
- Non-layer tensors (410.4 MiB):

  | tensor | MiB | read per token |
  |---|---|---|
  | `output.weight` (Q6_K) | 243.4 | all of it |
  | `token_embd.weight` (Q4_K) | 166.9 | one row per token |
  | `output_norm.weight` (F32) | 0.01 | all of it |

## Fault path
1. Model thread touches a missing page in the registered region
2. Handler thread reads the uffd message, finds the layer for that address
3. If the page is already being prefetched, wait for it; else read it now
4. UFFDIO_COPY into place (or UFFDIO_CONTINUE / ZEROPAGE if we change modes)

## Prefetch and eviction
- Entering layer i: queue layer i+1 (and i+2 if budget allows)
- Evict layer i-1 with MADV_DONTNEED
- Non-layer tensors (#5): pin `output.weight` and `output_norm`, because every
  token reads them in full. Demand-page `token_embd` and never prefetch it,
  because a token reads only one row. Whether some whole layers stay pinned
  too is decided in #20.
- Wrap around at the last layer back to layer 0 for the next token
