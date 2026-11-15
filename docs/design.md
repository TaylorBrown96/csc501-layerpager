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
Built in #15 (`src/pager/lp_fault.c`):
1. A model thread touches a missing page in the region. The kernel sends a
   fault message to the userfaultfd, and the thread waits.
2. The handler thread reads the message and fills the `io_chunk`-aligned chunk
   (4 MiB) around the page. Pages that aren't present yet, and that llama.cpp
   hasn't given back, are read with O_DIRECT into an aligned buffer and
   installed with `UFFDIO_COPY`. That also wakes every thread waiting in the
   range. A full pass over the model takes 502 faults.
3. When several threads fault in the same chunk, the extra messages are for
   pages the first fill already covered. The handler checks with `mincore`
   that such a page is really there, then just wakes the waiter.
4. `page_state` is only a hint. The faulting page itself is always filled, or
   woken if `mincore` shows it's there, so a stale PRESENT bit (say, from an
   eviction the state missed) can't leave a thread waiting forever. From
   `UFFDIO_COPY`, `EEXIST` means someone else filled the page (skip it and wake
   it), and `ENOENT` means llama.cpp unmapped the range (skip it).
5. A fill error the pager can't recover from aborts the process, because the
   faulting thread would otherwise hang silently.

Measured cost per 4 MiB chunk (idle VM):

| step | time | rate |
|---|---|---|
| O_DIRECT read | 0.67 ms | 6.2 GB/s |
| `UFFDIO_COPY` | 1.95 ms | 2.2 GB/s, 1.9 us per page |
| plain `memcpy` (for comparison) | 0.35 ms | 12 GB/s |

`UFFDIO_COPY` costs 5.6 times a plain copy, because it allocates, charges and
maps each page separately. So one handler thread fills at most about 1.6 GB/s.
The demand-only scan in `build/lp_fault_test` reached 0.9-1.5 GB/s (2.7-4.5 ms
per fault, varying with VM noise).

At 50%, an ideal pager reads about 931 MiB per token (#12). At that rate, one
fill thread needs about 0.6 s per token, which gives a bound of about
1.6 tok/s, or 2.7x mmap. So prefetch (#19) should fill with more than one
thread. If the copy still dominates, the fallback is a cheaper install: a
shmem-backed region with `UFFDIO_CONTINUE` (minor faults) reads straight into
the pages and maps them without copying (#21).

**Memory budget (#17).** Swap is off in the cgroup, so the kernel can't
reclaim the pager's anonymous pages: going over `memory.max` means an OOM kill.
So the pager enforces its own budget, `LP_BUDGET`. Set it to the cap minus
llama.cpp's own memory; `850M` works at 50%. Before a fill that would go over
the budget, it evicts whole chunks with `MADV_DONTNEED`, oldest fill first
(FIFO), and never the chunk being filled. This is correct but deliberately not
smart: on llama.cpp's cyclic access it re-reads almost the whole model every
token, just like mmap. #20 replaces it with layer-aware eviction. Resident
pages are counted on transitions (filled, evicted, unmapped), and the count
matches `mincore` exactly (`build/lp_fault_test`).

Measured with `scripts/bench/check_identical.sh 50% 850M` (demand paging only,
before prefetch):
- **Correct and within the cap:** identical output to plain mmap, and the
  cgroup's `memory.peak` was 952 MiB against the 1003 MiB cap. The pager's own
  peak was 849.7 MiB, there was no OOM kill, and `max_events` was 0, so the
  kernel never had to reclaim.
- **As slow as mmap, as expected:** 0.54-0.57 tok/s against mmap's 0.60, with
  60.7 GiB read for 32 tokens.
- **The page cache stays flat:** after the run, the only cached parts of the
  model are its first 6.1 MB (llama.cpp's own buffered read of the 5.96 MB
  header) and its last page. None of the weights the pager read are cached.

## Prefetch and eviction
- Entering layer i: queue layer i+1 (and i+2 if budget allows)
- Evict layer i-1 with MADV_DONTNEED
- Embeddings / output tensors: decide pin vs. page
- Wrap around at the last layer back to layer 0 for the next token
