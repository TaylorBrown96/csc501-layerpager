# LayerPager design notes

Living document. Update as decisions are made; link the issue that made each one.

## Open decisions
- [x] How the pager hooks into llama.cpp: **LD_PRELOAD shim** on `mmap` of the
      .gguf, no llama.cpp changes (#13, see "Hooking into llama.cpp" below)
- [x] How the pager learns "model is now at layer i": a **tripwire page** in
      each layer's first weight, no llama.cpp hook (#18, see "Layer tracking"
      below)
- [x] O_DIRECT alignment: reads are rounded out to whole 4 KiB pages; the
      pager always reads whole pages, which is the fast path (#16, `lp_io.c`)
- [ ] Prefetch depth (1 vs 2) as a function of the memory limit
- [x] Baseline 2 `WILLNEED`: the whole file once, not per layer (#8, see
      "Baseline 2" below)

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

## Layer tracking (#18)
**A tripwire page per unit.** The units are layers 0-35, then the output
tensors as unit 36 (`output_norm`, then `output`). Each unit's tripwire is the
one page that lies wholly inside its first weight: `blk.N.attn_norm.weight`
(8 KiB) or `output_norm.weight`. That weight's first and last pages are shared
with neighbours in the file (no edge is page-aligned, #5), but the page wholly
inside it is read by nothing except the first op of its unit. So a fault on
it means "the model just started unit N".
- **Armed tripwires stay missing.** A fill never installs an armed tripwire
  except on its own fault, so reading the tensor next to it in the file
  doesn't trip it.
- **Re-arming.** When unit N starts, the tripwire of the unit before it (the
  one last entered) is re-armed: marked again and dropped with
  `MADV_DONTNEED`. That unit has finished reading its first weight, and the
  next token will fault on it again. After unit 36 comes unit 0 of the next
  pass.
- **Any fault on a tripwire page counts as an entry,** even if eviction rather
  than re-arming made the page missing. Duplicate fault messages from several
  threads, and a refault inside the same unit, count once.
- **Where it lives.** The pager reads the tensor table straight from the GGUF
  header (`lp_gguf.c`, which matches `gguf_layers.py` on all 435 tensors), so
  there's no extra file to pass in. `lp_current_layer()` and `lp_layer_log()`
  expose the result, and the shim writes the log with `LP_TRACE=<file>`.
  `LP_TRIPWIRES=0` turns it off.

**Measured on llama.cpp** (baseline 1 command, `LP_TRACE`):
- **Exact:** 33 passes (1 warmup, 1 prompt batch, 31 generated tokens, matching
  llama.cpp's own counts), logged as exactly 33 x (0..36) in order: 1221
  entries, with no misses or extras. The same holds at a 50% cap, with 14,981
  chunk evictions going on.
- **Agrees with llama.cpp's timing:** pass length from the tripwires is
  134.1 ms, against llama.cpp's own 134.3 ms per token.
- **Per-layer time:** 3.27 ms median, very even (3.13-3.47 ms). That's the
  window prefetch has per layer (#19).
- **Cost:** below the VM's run-to-run noise. Over 6 alternating runs each, the
  median was 135.4 ms/token with tripwires on and 137.4 off. The expected
  cost is 37 faults of ~25 us per token, about 0.7%.

Since the tripwires fire at the first op of each layer, in order, with no
noise, an explicit hook in llama.cpp's layer loop (`cb_eval` or a patch) isn't
needed.

## Prefetch and eviction
- Entering a unit queues prefetch of the units ahead (#19, below) and evicts
  the previous unit if it's streamed (#20, below).
- After the last layer comes the output unit, then layer 0 of the next token.

### Prefetch (#19, `src/pager/lp_prefetch.c`)
- **What gets queued.** When the model enters unit u (its tripwire), the
  handler queues the units ahead in execution order that are missing pages:
  up to `prefetch_depth` streamed layers (default 2), plus any pinned units
  still cold on the first pass, which don't count toward the depth. A unit is
  queued only while it fits in the budget (that's "i+2 only if it fits"), only
  once at a time, and as `io_chunk`-sized jobs.
- **Workers** (`io_threads`, default 3, see Tuning) take jobs in order and read and install
  pages like the fault handler does. Several are needed because
  `UFFDIO_COPY` caps one thread at about 1.6 GB/s (#15).
- **No double fills.** Every fill, by a worker or by the handler, first claims
  its pages with an atomic INFLIGHT bit. A page someone else holds is
  skipped, and eviction never drops an INFLIGHT page. If the model faults on
  a page a worker is still reading (a *late* fault), the handler fills just
  that page, and whichever `UFFDIO_COPY` lands second gets `EEXIST`. So at most
  that page is read twice, and nobody waits on anybody.
- **Stale jobs are dropped.** A job for a unit the model has already passed is
  skipped.
- **Stats.** `prefetch_bytes`, `prefetch_hits` (pages installed by prefetch)
  and `late_faults` sit next to `faults` and `bytes_read`. The shim's stats
  line prints them. `LP_IO_THREADS=0` turns prefetch off.

In `build/lp_prefetch_test` (the simulated model with llama.cpp-like compute
time, 850 MiB budget), passes ran 2.65x faster with prefetch, and 90% of the
bytes came from prefetch. Each pass read 1.4% more than the streamed layers,
the budget held, and the layer log stayed exact. The test also caught a race
that's fixed here: the handler used to check pages without claiming them, so
a worker could read the same pages at the same time (4.8% extra reads).

Measured on llama.cpp (`check_identical.sh`, 2 workers, depth 2):

| cap | `LP_BUDGET` | tok/s | demand only (#20) | mmap (#4) | vs mmap | prefetched | cgroup peak |
|---|---|---|---|---|---|---|---|
| 25% (501 MiB) | 400M | 0.96 | 0.71 | 0.59 | 1.6x | 97.6% | 496 MiB |
| 50% (1003 MiB) | 850M | 1.44-1.46 | 0.83-0.96 | 0.60 | 2.4x | 99.0% | 950 MiB |
| 75% (1505 MiB) | 1350M | 1.89 | 1.29 | 0.58 | 3.3x | 99.5% | 1417 MiB |

Every run had output identical to plain mmap, `oom_kill` 0 and `within_limit`
yes. Prefetch threads at 50% gave 1 thread 1.14 tok/s (37,336 late faults,
it can't keep up), 2 threads 1.46, and 3 threads 1.51 (0 late faults).

**Leave about 125 MiB of the cap for llama.cpp's own memory.** With prefetch
the pager uses its whole budget, and the cgroup peak was about budget + 110
MiB: 496 of 501 MiB at 25% with 400M, and 491 with 380M. So use
`LP_BUDGET` = cap - 125 MiB, which is about 375M / 875M / 1375M for 25 / 50 /
75%. Choosing these per cap, along with depth and threads, is #21.

### Eviction and the resident set (#20, `src/pager/lp_policy.c`)
With a budget (`LP_BUDGET`), the pager splits the units into **pinned** and
**streamed**:
- **Pinned: the output unit, plus as many layers as fit.** The output unit
  (`output.weight` + `output_norm`, 243 MiB) is read in full every token (#5).
  The budget keeps a reserve of two streamed layers (2 x 47 MiB), one chunk,
  and 16 MiB for `token_embd` rows. Pinned pages are never evicted.
- **Pinned layers are spread evenly.** Bytes read per token = all layers -
  pinned layers, whichever layers are pinned. Spreading them leaves pinned
  layers between the streamed ones, so prefetch (#19) can load the next
  streamed layer while those are computed.
- **Streamed layers are evicted when the model enters the next unit.** Their
  pages go with `MADV_DONTNEED` the moment the next unit's tripwire fires (#18).
  Nothing reads them again until the next token.
- **Fills stay inside the faulting unit.** A fault fills only that unit's pages
  in its chunk (plus pinned pages). A fault on a page holding bytes of two
  units (a layer edge) or on `token_embd` fills just that page. (Without this,
  a fault on a layer's first page filled part of the file-neighbour layer
  while the model was elsewhere. `build/lp_evict_test` caught it.)
- **FIFO is the safety net** if the resident count would still go over the
  budget. It never evicts pinned pages.

Plans for our model: 400M gives output + 0 layers, 850M gives output + 10
layers (every 3rd or 4th), and 1350M gives output + 21 layers. In
`build/lp_evict_test`, passes after the first read exactly the streamed
layers' pages (1591.4 / 1138.1 / 671.4 MiB), the pager never went over the
budget, and no streamed page stayed resident.

Measured on llama.cpp (`scripts/bench/check_identical.sh`, demand paging only,
before prefetch):

| cap | `LP_BUDGET` | tok/s | mmap (#4) | read for 32 tokens | cgroup peak |
|---|---|---|---|---|---|
| 25% (501 MiB) | 400M | 0.71 | 0.59 | 52.8 GiB | 394 MiB |
| 50% (1003 MiB) | 850M | 0.83-0.96 (2 runs) | 0.60 | 38.3 GiB | 847-871 MiB |
| 75% (1505 MiB) | 1350M | 1.29 | 0.58 | 23.3 GiB | 1314 MiB |

Every run had output identical to plain mmap, `oom_kill` 0 and `within_limit`
yes. At 50% that's already 1.4-1.6x mmap without prefetch (FIFO in #17 got
0.57). The limit is now the single fill thread (about 1.6 GB/s, #15). The
reserve for a second streamed layer is room that prefetch (#19) will use: at
25% the pager peaked at 291 MiB of its 400 MiB.

### Tuning (#21)
**Method.** `scripts/bench/tune_pager.sh` runs baseline 1's command on
LayerPager, cold cache, under each cap, with `LP_BUDGET` = cap - 125 MiB. Each
run checks that the output matches plain mmap. The main sweep was depth
{1, 2} x chunk {1M, 2M, 4M, 8M} x caps with 2 threads, plus threads {1, 3},
2 runs each (`results/tune_pager.csv`). `-c` then reran the finalists,
3 threads and 4M chunks at depth {1, 2}, 3 runs each
(`results/tune_pager_confirm.csv`). All 78 runs had identical output, no OOM
kill, and stayed within their cap.

**Main sweep, 2 threads** (median tok/s of 2 runs):

| chunk | 25% d1 | 25% d2 | 50% d1 | 50% d2 | 75% d1 | 75% d2 |
|---|---|---|---|---|---|---|
| 1M | 0.96 | 0.89 | 1.23 | 1.20 | 1.78 | 1.96 |
| 2M | 1.02 | 0.95 | 1.40 | 1.44 | 1.93 | 2.06 |
| 4M | 1.04 | 1.02 | 1.48 | 1.33 | 1.83 | 1.96 |
| 8M | 1.11 | 1.12 | 1.43 | 1.36 | 2.04 | 1.98 |

**Threads, depth and headroom at 4M** (median tok/s, number of runs in
brackets; headroom is the cap minus the highest cgroup peak):

| cap | 1 thread, d2 | 2 threads, d2 | 3 threads, d1 | 3 threads, d2 | headroom d1 / d2 (3 threads) |
|---|---|---|---|---|---|
| 25% | 0.83 (2) | 1.02 (2) | **1.12** (3) | 1.12 (5) | 47 / 12 MiB |
| 50% | 1.10 (2) | 1.33 (2) | **1.56** (3) | 1.55 (5) | 96 / 49 MiB |
| 75% | 1.62 (2) | 1.96 (2) | 2.05 (3) | **2.24** (5) | 131 / 84 MiB |

Runs of the same setting differ by up to about +/-0.25 tok/s on this VM (#12),
so only differences bigger than that count. What does count:
- **Threads: 3.** One thread can't keep up: tens of thousands of late faults,
  and the slowest at every cap. Three beat two by 10-17% at every cap. At 25%
  and 50%, even the slowest 3-thread run beat the fastest 2-thread run. Late
  faults drop 4x or more (median 5296 -> 1219, 1592 -> 215, 566 -> 0).
  Three prefetch threads plus the handler share
  the 4 vCPUs with llama.cpp's 4 threads and still come out ahead, because
  `UFFDIO_COPY` time (#15) is the bottleneck. The default is now 3.
- **Chunk: 4M.** 1M is the worst at almost every cap (more late faults, less
  prefetched). 2M, 4M and 8M are within noise of each other, and 8M raises
  the memory peak.
- **Depth: 1 at 25% and 50%, 2 at 75%.** Depth 2 is no faster at 25% and 50%,
  and it costs 35-47 MiB of cgroup headroom. At 25% that leaves only 12 MiB
  between the peak and the cap. At 75% depth 2 was about 9% faster (within
  the noise), with room to spare.

**Settings for the experiments** (all with `LP_IO_THREADS=3 LP_IO_CHUNK=4M`):

| cap | `LP_BUDGET` | `LP_PREFETCH_DEPTH` | tok/s | mmap (#4) | vs mmap | cgroup peak |
|---|---|---|---|---|---|---|
| 25% (501 MiB) | 375M | 1 | 1.12 | 0.59 | 1.9x | 454 MiB |
| 50% (1003 MiB) | 875M | 1 | 1.56 | 0.60 | 2.6x | 907 MiB |
| 75% (1505 MiB) | 1375M | 2 | 2.24 | 0.58 | 3.9x | 1421 MiB |

The mmap numbers are single runs from #4. The 10-run matrix (#23) will give
both sides properly. Seen as one rule: give prefetch a second layer of
lookahead only when the cap leaves room for it (75% here).

## Hooking into llama.cpp (#13)
**Decision: an `LD_PRELOAD` shim (`build/liblayerpager.so`), with no changes
to llama.cpp.**

Here is everything llama.cpp does with the model file, traced with
`build/mmap_trace.so` (`src/tools/mmap_trace.c`) on `llama-completion` with
the baseline 1 arguments:

```
posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)
mmap(NULL, 2104932768, PROT_READ, MAP_SHARED|MAP_POPULATE, fd, 0)   the whole file
posix_madvise([0, 2104932768), POSIX_MADV_WILLNEED)
munmap([0, 5955584))           end of loading: the header, rounded inward to whole pages
  ... prompt and 32 tokens: no calls at all ...
munmap([5955584, 2104932768))  teardown: the rest
```

llama.cpp reads the header with `fread` into its own buffers, never through
the mapping. During generation it reads weights only with ordinary loads from
the mapping, so the shim has very little to handle:
- **`mmap` of the GGUF file:** call `lp_open()` and return its region instead.
  The file is matched by the device and inode of `$LP_MODEL`, so symlinked
  paths still match. Drop `MAP_POPULATE`, which would fault in the whole file.
  Every other `mmap` goes straight to libc.
- **`madvise`/`posix_madvise` on the region from llama.cpp:** return 0 and do
  nothing, because the pager decides what is resident.
- **`munmap` inside the region:** first make the pager stop using that range
  (no copies in flight, no more prefetch into it), then unmap it. The munmap
  that covers the rest of the region acts as `lp_close()`.
- **`posix_fadvise` on llama.cpp's fd:** pass it through. The pager reads
  through its own `O_DIRECT` fd.

Why not patch llama.cpp's loader instead:
- **Fairness:** the shim runs exactly the same `llama-completion` binary and
  arguments as baseline 1, plus environment variables. Only the paging changes
  between configs, which is the comparison we want.
- **No fork:** there is no fork of the submodule to maintain and rebuild.
- **The hook isn't needed:** the one thing a patch would add is an explicit
  "now at layer i" hook. #18 plans a tripwire page on each layer's
  `attn_norm.weight` instead, which needs no hook. If the tripwire doesn't
  work, llama.cpp's per-tensor `cb_eval` callback or a small patch can still be
  added then.

Constraints this puts on the pager (#14, #15):
- **User-mode-only userfaultfd.** `vm.unprivileged_userfaultfd` is 0 and
  `/dev/userfaultfd` is root-only, so the pager uses `UFFD_USER_MODE_ONLY`,
  which works without sudo (#2). If the kernel touches a missing page in the
  region (for example, a `read()` syscall into it), the fault is not sent to
  us, and the syscall fails with `EFAULT` instead. llama.cpp never does this
  (see the trace). The pager itself must never `read()` into the region:
  it reads into a buffer and then uses `UFFDIO_COPY`.
- **Same size and offsets as the file.** The region covers the whole file and
  region offset = file offset, because llama.cpp computes tensor pointers as
  base + file offset.
- **`--load-mode mmap`.** The layerpager config must pass it, as baseline 1
  does. `none`, `mlock` and `dio` read the weights into llama.cpp's own memory
  instead of mapping the file, so there would be nothing to page. `mmap+mlock`
  would try to lock the region and fault all of it in. The default `auto` maps
  too, but stating `mmap` keeps every config's arguments identical.
- **Dynamically linked calls only.** The shim only sees calls that go through
  the dynamic linker. That holds here: libllama and libggml are shared
  libraries, and the trace caught every call.

Run command for the `layerpager` config (the environment variable names get
settled in #14):

```
LD_PRELOAD=$PWD/build/liblayerpager.so LP_MODEL=models/<model>.gguf LP_MAP=results/layer_map_<model>.csv \
  third_party/llama.cpp/build/bin/llama-completion <baseline 1 arguments>
```

## Baseline 2: mmap + madvise (#8)
**Decision: `MADV_SEQUENTIAL` plus `MADV_WILLNEED` on the whole file once,
right after llama.cpp maps it.** No per-layer `WILLNEED`. The shim is
`build/libmadvise_shim.so` (`src/tools/madvise_shim.c`), an `LD_PRELOAD` shim
like LayerPager's, so llama.cpp is not changed and the hints can be turned on
and off with an environment variable (`MA_MODEL` unset = plain mmap).

llama.cpp already does a whole-file `POSIX_MADV_WILLNEED` and `MAP_POPULATE`
at load ("Hooking into llama.cpp" above), and the shim leaves those calls
alone. What the shim adds is `MADV_SEQUENTIAL` on the mapping: bigger
readahead on each fault, and the kernel doesn't count these pages as recently
used when it reclaims, so weights the model has finished with go first.

**Per layer, the other option.** To give `WILLNEED` the same knowledge of the
current layer as the pager, the shim has a `layer` mode
(`MA_WILLNEED=layer`). It uses the same units and tripwire pages as "Layer
tracking" above, but without userfaultfd: a tripwire is armed with
`mprotect(PROT_NONE)`, its first read raises `SIGSEGV`, and the handler makes
the page readable again and wakes a helper thread. The helper re-arms the
other tripwires and calls `MADV_WILLNEED` on every extent of the next
`MA_DEPTH` units. It is exact: about 1,220 unit entries per run (33 passes x
37 units), and the output is byte-identical to plain mmap.

**Measured** (`results/madvise_modes.csv`): cold cache, baseline 1 command,
through `run_limited.sh`. Medians of 3 runs for `seq` and `layer1` at 25% and
75%, single runs otherwise. Every run's output was identical to plain mmap,
with no OOM kill.

| cap | plain mmap | `seq` only | `seq` + `file` | `seq` + `layer`, depth 1 | depth 2 |
|---|---|---|---|---|---|
| 25% | 0.55 tok/s | 0.82 | 0.82 | 0.67 | 0.66 |
| 50% | 0.58 | 0.97 | 0.95 | 0.93 | 0.93 |
| 75% | 0.59 | 0.91 | 0.88 | 0.92 | 0.90 |

- **`MADV_SEQUENTIAL` is the whole gain.** It is 1.5-1.7x faster than plain
  mmap and reads 19-32% less from disk (42-50 GiB vs 60-61 GiB per run).
- **Whole-file `WILLNEED` adds nothing** beyond what llama.cpp already does,
  as expected. It's on by default anyway, so the config states both hints.
- **Per-layer `WILLNEED` never helps.** At 25% it is about 18% slower than
  `seq` alone, with 455k vs 383k major faults and about 10 GiB more read: the
  next layer, read early, is evicted before the model gets to it. At 50% and
  75% it is within noise. Depth 2 is no better than depth 1.
- **Per-layer mode also goes slightly over the cap.** Its cgroup
  `memory.peak` was 1-2 pages (up to 4.9 KiB) above `memory.max` in 9 of 10
  runs. The other modes stayed under in every run. That's too small to matter
  for memory use, but `run_limited.sh` reports `within_limit: no`, and the
  baseline should have no asterisks.

So the `madvise` config is the shim with its defaults (`seq` + `file`). The
`layer` mode stays in the code so the comparison can be rerun.
