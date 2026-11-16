# Experiment plan

| Factor | Levels |
|--------|--------|
| Config | plain mmap, mmap + madvise, LayerPager |
| Memory limit | 25%, 50%, 75% of model size (plus unlimited as reference) |
| Runs | at least 10 per cell, cold cache each run |

Metrics per run: mean and p99 per-token latency, tokens/sec, major faults,
bytes read from storage, peak memory (cgroup memory.peak).

Faults, bytes read and peak memory come from `run_limited.sh`'s summary
(`major_faults`, `read_bytes`, `peak_bytes`, #10). `read_bytes` counts
O_DIRECT reads too, so it compares all three configs. `major_faults` doesn't
count LayerPager's userfaultfd faults, so for that config also report the
pager's own `faults=` count (`scripts/bench/README.md`, `run_limited.sh`).

Per-token latency and tokens/sec come from `build/libtoken_timer.so` (#9),
preloaded with every config. It writes one CSV row per forward pass, and
`scripts/analysis/token_stats.py` computes mean, p99 and tokens/sec per run
(`scripts/bench/README.md`). tokens/sec is llama.cpp's own definition:
generated tokens / time in their forward passes. p99 is taken over all the
tokens of a cell's runs, since one run has only 31.

The matrix is run with `scripts/bench/run_matrix.sh` (#11): every config
under every cap, cold cache each run, interleaved in a seeded random order
per round, one folder per run under `results/raw/`. Then
`scripts/analysis/collect_runs.py` writes one CSV row per run.

Report: median and spread (IQR or min/max) per cell.

Best-case bound per pass: max(compute time, I/O time), where
- compute time = per-token time with no memory limit and warm cache
- I/O time = bytes per pass / measured sequential O_DIRECT read bandwidth

Success: at 50% limit, LayerPager >= 1.5x faster than plain mmap (mean
latency), faster than madvise, and peak memory under the limit.

## Model and build (#3)

  model:   qwen2.5-3b
  file:    qwen2.5-3b-instruct-q4_k_m.gguf
  source:  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
  size:    2104932768 bytes (2007 MiB)
  sha256:  626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d
  memory limits (of file size):
    25%: 526233192 bytes (501 MiB)
    50%: 1052466384 bytes (1003 MiB)
    75%: 1578699576 bytes (1505 MiB)

llama.cpp: submodule pinned at `8ca4060b7`, built with `scripts/env/build_llama.sh`.
Use `llama-completion` for one-shot runs (`llama-cli` is chat-only in this version).

Baseline with no memory limit (cold cache, `-n 32 -t 4 -c 512 --no-repack`):
about 8.1 tokens/sec generation, 18 tokens/sec prompt.

## Run settings for every config

- `--no-repack` for all configs. By default llama.cpp copies Q4_K weights into
  anonymous memory in a new layout, so they are not served from the mmap. Under
  a cap that copy can't be evicted, and the run is OOM-killed instead of paging
  (see #4).
- `-c 512`. The default context comes from the model (32k), which sets aside
  about 1.2 GB of KV cache and counts against `memory.max`.
- Every run goes through `scripts/bench/run_limited.sh <pct>%` after
  `scripts/bench/drop_caches.sh` (#6). Swap is off in the cgroup. Peak memory
  is the cgroup's `memory.peak`, and a run with `oom_kill > 0` is invalid.
  `scripts/bench/verify_limit.sh` checks the cap on a new VM.
- The `layerpager` config is the same `llama-completion` command with the
  pager preloaded, using the settings tuned in #21 (`docs/design.md`, "Tuning"):

  ```
  env LD_PRELOAD=$PWD/build/liblayerpager.so LP_MODEL=models/<model>.gguf \
      LP_BUDGET=<375M|875M|1375M> LP_PREFETCH_DEPTH=<1|1|2> LP_IO_THREADS=3 LP_IO_CHUNK=4M \
      third_party/llama.cpp/build/bin/llama-completion <same arguments>
  ```

  The three values are for the 25 / 50 / 75% caps. `LP_BUDGET` leaves about
  125 MiB of the cap for llama.cpp's own memory.

## Baseline 1: plain mmap (#7)

Stock llama.cpp with default mmap loading. Run with `build/baseline_mmap <pct>%`
(source `src/tools/baseline_mmap.c`), which drops caches and runs:

```
scripts/bench/run_limited.sh <pct>% third_party/llama.cpp/build/bin/llama-completion \
  -m models/qwen2.5-3b-instruct-q4_k_m.gguf -p 'The operating system kernel is responsible for' \
  -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap
```

`baseline_mmap` also preloads `build/libtoken_timer.so` (#9), which writes
the per-token CSV next to the log. It only times the passes: with no cap it
measured 8.52 tok/s, vs 8.51 without it.

This llama.cpp version has no `--no-mmap` / `--mlock`; loading is set by
`--load-mode` (default `auto` = mmap). We pass `--load-mode mmap` explicitly.
The modes `none`, `mlock`, `mmap+mlock` and `dio` must not be used for this
baseline.

First run at 50% (cold cache): 0.54 tok/s eval, 207,764 major faults,
`memory.peak` 1003 MiB (within the cap), no OOM. Generated text is identical
to the #4 run with the same seed.

## Baseline 2: mmap + madvise (#8)

The baseline 1 command with `build/libmadvise_shim.so` preloaded. It adds
`MADV_SEQUENTIAL` and a whole-file `MADV_WILLNEED` to llama.cpp's mapping
(see `docs/design.md`, "Baseline 2", for why not per layer):

```
scripts/bench/run_limited.sh <pct>% env LD_PRELOAD=$PWD/build/libmadvise_shim.so \
  MA_MODEL=models/qwen2.5-3b-instruct-q4_k_m.gguf \
  third_party/llama.cpp/build/bin/llama-completion <baseline 1 arguments>
```

Cold cache, single runs: 0.82 / 0.95 / 0.88 tok/s at 25 / 50 / 75%,
vs 0.55 / 0.58 / 0.59 for plain mmap in the same session. Output identical to
plain mmap, no OOM, peak within the cap. Data: `results/madvise_modes.csv`.

## VM (#1)

Both VMs (Taylor's and Ayden's) match:

- Ubuntu 24.04.2 LTS, stock kernel 6.8.0-54-generic (the VCL image's kernel;
  all experiments use it)
- 4 vCPU, 7.8 GiB RAM, 2 GiB swap (swap is off inside the cgroup scope:
  `run_limited.sh` sets `MemorySwapMax=0`)
- Local disk: 97 GB ext4 on `/dev/mapper/ubuntu-root` (virtio disk)
- NCSU drive: NFS v4 at `/mnt/ncsudrive/<letter>/<unity id>`, where the repo lives

`models/` and `third_party/llama.cpp/build` are symlinks to `~/layerpager-local`
on the local ext4 disk, because page cache and O_DIRECT results mean nothing on
NFS. VCL wipes the local disk when the reservation ends, so after a new
reservation, re-run `setup_vm.sh`, `build_llama.sh` (about 8 to 9 min) and
`get_model.sh`. If `setup_vm.sh` hits a dpkg lock right after boot, run
`sudo systemctl stop apt-daily.service` and retry.

## First-week check: plain mmap under a cap (#4)

One cold-cache run per limit, `--no-repack`, same prompt, `-n 32 --ignore-eos -t 4 -s 42`.

| Limit | tok/s | Major faults | Read from disk |
|---|---|---|---|
| none | 8.12 | 88 | 2.0 GiB |
| 100% | 8.91 | 1,456 | 2.2 GiB |
| 75% | 0.58 | 211,739 | 60 GiB |
| 50% | 0.60 | 213,254 | 61 GiB |
| 25% | 0.59 | 218,483 | 61 GiB |

Any cap below the model size gives about a 14x slowdown, and 75/50/25% are
about the same: each token reads nearly the whole model, because LRU evicts
the pages the next pass needs. Rough best case at 50% (reading about 1 GB per
token at about 1.1 GB/s) is about 1.9x over mmap, so the 1.5x target has only
a little headroom. #12 should confirm the bandwidth with fio.
(#12 measured it: O_DIRECT reads are much faster than 1.1 GB/s. See below.)

## Best-case bound (#12)

Bound per token = max(compute time, I/O time). Measured on 2026-11-14 on an
idle VM (kernel 6.8.0-54-generic, llama.cpp `8ca4060b7`).

**Compute time:** `scripts/bench/compute_time.sh` runs the baseline 1 command
with no cap and a warm page cache. The median over 13 runs is **129 ms/token
(7.7 tokens/s)**. The range was 114-208 ms: 9 runs fell between 114 and 138 ms,
and 4 were between 181 and 208 ms. The VM reported no CPU steal, so the slow
runs are probably other activity on the VM disturbing `-t 4` on 4 vCPUs. This
is why every cell gets 10 runs and a median.

**I/O bandwidth:** `scripts/bench/io_bandwidth.sh`, reading the model file on
the local ext4 disk. Median of 10 runs (two sessions of 5, which agreed within
about 10%), in MB/s (10^6 bytes per second):

| chunk | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| O_DIRECT 256K | 1,744 | 3,475 | 6,564 |
| O_DIRECT 1M | 2,794 | 5,323 | 9,893 |
| O_DIRECT 4M | 7,075 | 11,068 | 17,550 |
| buffered 1M (after `drop_caches.sh`) | 1,245 | | |

One extra 1M x 4 run between the sessions read at only 3.1 GB/s, so a single
measurement can be far off.

The buffered rate is close to the ~1.1 GB/s that mmap reached under a cap
(#4). With the same chunk size and one thread, O_DIRECT reads 2.8 GB/s and
buffered reads 1.25 GB/s. So the limit for buffered reads (and for mmap) is the
kernel's page cache path, not the disk.

**The disk is almost certainly cached by the VCL host.** 17.5 GB/s is more
than any single physical disk can deliver, so these O_DIRECT reads are very
likely served from the host's memory cache of our disk image.
`drop_caches.sh` clears the VM's page cache, but it can't clear the host's.
Every config reads the same file, so this is fair between configs. Still, the
report should say "cold VM cache" rather than "cold disk", and the results
could change if the host drops its cache.

**Bound per limit.** This assumes an ideal pager:
- Every token touches 1834.8 MiB of weights: all 36 layers (1591.4 MiB) plus
  `output` and `output_norm` (243.4 MiB). Only one ~1 KiB row of `token_embd`
  is read per token, so it is left out.
- About 100 MiB of the cap goes to non-weight memory (KV cache, compute
  buffers, the binary). This is from the 82 MiB in #4, rounded up.
- The pager keeps (cap - 100 MiB) of weights resident across tokens and reads
  the rest every token.

| cap | weights kept | read per token | I/O time at 1M x 4 threads | bound | mmap (#4) |
|---|---|---|---|---|---|
| 25% (501 MiB) | 402 MiB | 1433 MiB | 152 ms | 6.6 tok/s | 0.59 tok/s |
| 50% (1003 MiB) | 904 MiB | 931 MiB | 99 ms | 7.7 tok/s (compute) | 0.60 tok/s |
| 75% (1505 MiB) | 1406 MiB | 429 MiB | 45 ms | 7.7 tok/s (compute) | 0.58 tok/s |

With parallel O_DIRECT reads, reading is not the limit at 50% or 75%. The
bound is compute, about 13x faster than mmap at 50%, so the 1.5x target is not
limited by the disk. The real limits will be the pager's own costs:
- `UFFDIO_COPY` copies every byte read into the region (about 0.9 GiB per
  token at 50%).
- Loader threads share the 4 vCPUs with llama.cpp's 4 compute threads.

With a single loader thread at 1 MiB (2.8 GB/s), the bound at 50% drops to
about 2.9 tok/s, so the number of loader threads and the chunk size matter
(#21).

## Kernel-side fault handling (#22)

**How:** `scripts/analysis/trace_faults.sh <mmap|layerpager> <cap>` runs
baseline 1's command once (cold cache, under `run_limited.sh`) while
`scripts/analysis/fault_latency.bt` traces the kernel. The layerpager config
uses the #21 settings. It needs no custom kernel: bpftrace's `fentry`/`fexit`
probes work on the stock 6.8.0-54-generic kernel through its BTF, so we never
left that kernel. The reports are `results/fault_trace_<config>_<cap>.txt`.

**What's measured:**
- **llama.cpp's threads:** every page fault, timed from the first
  `handle_mm_fault` call to the one that finishes it. A fault that waits
  returns `VM_FAULT_RETRY` and runs again; that retry is added to the same
  fault.
- **LayerPager's threads:** the kernel half of `UFFDIO_COPY`
  (`mfill_atomic_copy`).

Results (32 tokens per run; fault time is summed over llama.cpp's threads, so
it can exceed wall time):

| cap | config | tok/s (traced) | faults on weights | average per fault | time in faults | `UFFDIO_COPY` in kernel |
|---|---|---|---|---|---|---|
| 25% | mmap | 0.46 | 1,729,281 | 373 us major, 109 us minor | 247.2 s | - |
| 25% | layerpager | 1.04 | 6,499 | 1.67 ms | 10.8 s | 2.61 us/page |
| 50% | mmap | 0.47 | 1,727,694 | 355 us major, 105 us minor | 234.9 s | - |
| 50% | layerpager | 1.62 | 3,987 | 1.75 ms | 7.0 s | 2.55 us/page |
| 75% | mmap | 0.46 | 1,702,629 | 387 us major, 111 us minor | 250.1 s | - |
| 75% | layerpager | 2.27 | 1,491 | 2.22 ms | 3.3 s | 2.25 us/page |

What it shows:
- **mmap takes ~1.7M faults at every cap.** It re-reads nearly the whole model
  every token (#4), which is why 25/50/75% look the same. 216k-224k of the
  faults are major (the page isn't in the cache, so the fault starts the read).
  The other ~1.5M are counted as minor, yet still average about 105-111 us:
  the page was already being read in by readahead that another fault started,
  and the fault waited for that I/O. Those waits add up to 1.9-2.1x the time of
  the major faults.
- **LayerPager takes 266-1,142x fewer faults.** Each one takes longer (1.7-2.2
  ms), because it waits for a 4 MiB chunk or for a prefetch already in flight.
  1,221 of them are the tripwires (37 per pass, #18).
- **Time llama.cpp's threads spend in the fault path drops 23-76x** (247 -> 11 s,
  235 -> 7 s, 250 -> 3 s). That's the speedup's source: the work moved to the
  prefetch threads, which run while llama.cpp computes.
- **`UFFDIO_COPY` costs 2.25-2.61 us per page in the kernel.** That matches the
  1.9 us/page timed from user space in #15, and it's why prefetch needs
  several threads.
- **Tracing slows mmap a lot more than LayerPager.** mmap ran at 0.46-0.47
  tok/s under tracing, against ~0.6 untraced in #4, because it pays the probe
  cost on 1.7M faults. LayerPager was within its usual range. Use these runs
  for fault counts and times, and the untraced matrix (#23) for speed.
- The handful of other file faults in the layerpager runs (~550 per run) are
  llama.cpp's own executable and libraries loading after the cache drop, not
  the model. Those runs read the model only through O_DIRECT.

## Full matrix (#23)

**Run:** `scripts/bench/run_matrix.sh` with its defaults: mmap, madvise and
layerpager x 25/50/75% x 10 runs, 90 runs in all, each with a cold VM cache
and a seeded shuffle per round (seed 501). Run on 2026-11-15 from 20:25 to
21:55 EST on Taylor's VM, untraced. LayerPager used the #21 settings for each
cap.

`results/matrix_env.txt` records the setup (`scripts/bench/record_env.sh`,
which `run_matrix.sh` now runs at every start): the VM, kernel, llama.cpp
commit (`8ca4060b7`), repo commit, model sha256 and the shims' builds. It
marks the repo "with local changes"; that change was the env hook in
`run_matrix.sh` itself. No measured source had changed: `liblayerpager.so`
was built after the last `src/pager` commit (#21), and `make` had nothing to
rebuild.

**Validity:** all 90 runs exited 0 with no OOM kill, produced the same text as
the uncapped reference, and stayed under the cap. None needed a rerun.

**Files:**
- `results/runs.csv`: one row per run (`collect_runs.py`).
- `results/tokens_matrix.csv`: every forward pass of every run
  (`collect_runs.py --tokens`), 2,970 rows.
- `results/matrix_env.txt`: the setup record above.
- `results/compute_time_matrix.txt`: `compute_time.sh` just before the matrix,
  for #24's bound line.

**First look** (medians of 10 runs; #24 does the full summary). Faults are the
pager's own count for layerpager and `major_faults` for the others (#10).

| cap | config | tok/s, median (min-max) | mean ms/token | GiB read per run | faults | peak MiB |
|---|---|---|---|---|---|---|
| 25% (501 MiB) | mmap | 0.42 (0.38-0.47) | 2,413 | 61.3 | 215,580 | 501 |
| 25% | madvise | 0.54 (0.47-0.75) | 1,852 | 49.9 | 378,762 | 501 |
| 25% | layerpager | 0.83 (0.60-1.04) | 1,202 | 51.6 | 6,640 | 452 |
| 50% (1003 MiB) | mmap | 0.42 (0.36-0.45) | 2,364 | 61.3 | 211,196 | 1,003 |
| 50% | madvise | 0.62 (0.53-0.75) | 1,619 | 41.8 | 315,448 | 1,003 |
| 50% | layerpager | 1.29 (0.80-1.51) | 781 | 37.4 | 4,372 | 905 |
| 75% (1505 MiB) | mmap | 0.41 (0.39-0.43) | 2,442 | 60.1 | 207,133 | 1,505 |
| 75% | madvise | 0.64 (0.47-0.72) | 1,562 | 42.3 | 317,296 | 1,505 |
| 75% | layerpager | 1.75 (1.18-2.23) | 570 | 22.9 | 1,478 | 1,419 |

- At 50%, LayerPager's mean latency is 3.0x lower than mmap's (95% bootstrap
  CI 2.5-3.5x) and 2.1x lower than madvise's (1.7-2.5x). Even LayerPager's
  slowest run beat mmap's fastest by 1.75x.
- mmap and madvise reach the cap (their page cache fills it). LayerPager
  stays 50-99 MiB under it.
- mmap reads about 61 GiB per run at every cap, roughly the whole model every
  token, so more memory doesn't help it (#4, #22). LayerPager reads less as the
  cap grows (51.6, 37.4, then 22.9 GiB), because its pinned layers stay
  resident.
- At 25%, LayerPager reads slightly more than madvise (51.6 against 49.9 GiB)
  and is still 1.5x faster, because most of its reads happen on the prefetch
  threads while llama.cpp computes (#22).

**The host was noisy, so absolute speeds are low.** Every config ran slower
than in earlier sessions. For example, mmap ran at 0.42 tok/s against about
0.6 in #4, and LayerPager at 50% ran at 1.29 against 1.56 in #21. I/O was not
the cause:
- `io_bandwidth.sh` right after the matrix read 17.2 GB/s at 4M x 4 threads,
  against 17.5 in #12.
- LayerPager's fault stall per token was the same as in #21's confirm runs:
  243, 166 and 96 ms at 25/50/75%, against 233, 164 and 97 ms.

The extra time was all CPU-side. LayerPager's per-token time outside stalls
grew from 649, 477 and 354 ms to 956, 616 and 473 ms. `compute_time.sh` just
before the matrix had a normal median (124 ms/token, 129 in #12), but 6 of its
16 runs were 2-9x slower, and the VM reported no steal. So other tenants on
the VCL host were taking CPU on and off.

What this means for the results:
- The comparison between configs holds. Rounds were shuffled and no round was
  slow overall (each round averaged 0.93-1.06 of the cell medians), so the
  noise hit every config alike.
- Absolute tok/s are 17-30% below the earlier sessions, and spread and p99
  are inflated.
  This is worst for LayerPager (CV 15-20%, against 3-8% for mmap). Its I/O
  waits didn't change, so its time is mostly CPU time, and CPU is what the
  host was short of.
- Report these numbers as measured, with this caveat. A rerun on a quiet
  night, into a separate output folder, would give better absolute numbers
  but isn't needed for #25's criteria.

## Summary and plots (#24)

```bash
scripts/analysis/summarize.py     # results/runs.csv + tokens_matrix.csv -> results/summary.csv, results/plots/*.png
scripts/analysis/summarize.py --formats png,svg   # also SVG, for the report and slides
```

It needs matplotlib (`python3-matplotlib`, now in `setup_vm.sh`). Only valid
runs count. The script's docstring defines every column.

**`results/summary.csv`** has one row per (config, cap, metric): `n`,
`median`, `q1`, `q3`, `min`, `max`. It covers every per-run metric in
`runs.csv`, plus:
- `p99_pooled_ms`: the p99 over all 310 generated tokens of a cell, by the
  same nearest rank as `token_stats.py`.
- `bound` rows per cap: `compute_ms`, `io_ms`, the bound `mean_ms` (the larger
  of the two) and `tok_s`.

The bound uses the method from #12:
- compute is 124.0 ms/token, the median of the 16 runs in
  `compute_time_matrix.txt`.
- I/O is the 1834.8 MiB of weights per token, minus (cap - 100 MiB) kept
  resident, read at 9,893 MB/s.

That gives 152 ms (I/O-bound) at 25% and 124 ms (compute-bound) at 50% and
75%. Override with `--compute-ms` or `--bw-mbs`.

**Plots** in `results/plots/`. Each point is a cell's median, with IQR
whiskers. Each config keeps one color in every chart, and every line has a
direct label as well as the legend.

| plot | shows |
|---|---|
| `latency.png` | mean ms/token, with the best-case bound |
| `p99.png` | pooled p99 ms/token |
| `faults.png` | major faults for mmap/madvise, LayerPager's own uffd faults (log scale) |
| `bytes_read.png` | GiB read per run, with the whole model read on every pass (64.7 GiB) |
| `peak_memory.png` | cgroup peak, grouped bars with each cap marked |

What the plots show (medians):
- **Latency.** LayerPager is the only config that gets clearly faster as the
  cap grows: 1,202, then 781, then 570 ms. mmap stays flat at about 2.4 s,
  and madvise improves only a little (1,852 to 1,562 ms). LayerPager remains
  7.9x, 6.3x and 4.6x above the bound at 25/50/75%. #25 looks at that gap.
- **p99.** LayerPager has the lowest p99 at every cap (2,456, 2,308 and
  2,168 ms, against about 4.0-4.1 s for mmap). Relative to its mean,
  though, LayerPager's tail is wider: its p99 is 2.0-3.8x its mean, against
  1.7x for mmap and 1.9-2.1x for madvise. The slowest token falls on a
  different pass in nearly every run, so the tail is mostly the host noise
  from #23, not a pass that is always slow.
- **Faults.** LayerPager takes 32x, 48x and 140x fewer faults than mmap
  takes major faults. madvise takes more major faults than mmap but reads
  less.
- **Bytes read.** mmap reads 93-95% of "the whole model every pass" at
  every cap. LayerPager's reads fall with the cap (51.6, 37.4, then 22.9 GiB).
  madvise reads less than LayerPager at 25% (49.9 against 51.6 GiB) but stays
  at about 42 GiB above that.
- **Peak memory.** mmap and madvise fill the cap. LayerPager peaks at 452, 905
  and 1,419 MiB, 50-99 MiB under it.

## Success criteria (#25)

`scripts/analysis/check_success.py > results/success_check.txt` checks the
criteria at 50% from `results/runs.csv`, using `results/summary.csv` for the
bound. It exits 1 if any criterion fails. Its bootstrap is seeded, so the
output is the same on every run.

| criterion (50% cap) | result |
|---|---|
| mean latency at least 1.5x better than plain mmap | **PASS**: 3.03x (2,364 / 781 ms; 95% CI 2.50-3.53x). Even LayerPager's slowest run beats mmap's fastest by 1.75x. |
| beats madvise | **PASS**: 2.07x (1,619 / 781 ms; 95% CI 1.72-2.53x). LayerPager was faster in all 100 pairings of a madvise run with a LayerPager run. |
| peak memory under the limit | **PASS**: the highest peak of all 10 runs was 905.9 MiB against 1,003.7 MiB, with no OOM kills |
| how close to max(compute, I/O) | 781 ms is **6.3x the 124 ms bound** (madvise 13.1x, mmap 19.1x). See below. |

**Why LayerPager is 6.3x the bound.** At 50% the bound is compute (124
ms/token); reading the 931 MiB an ideal pager would need takes only 99 ms.
LayerPager isn't held back by I/O, though. Its time is CPU:
- **Fault waits are a small part.** llama.cpp's threads wait in faults for
  166 ms per pass, 21% of a token.
- **The machine is nearly full.** The run uses 335% CPU of the 4 vCPUs'
  400%: 2.77 CPU-seconds per pass, against about 0.56 for compute alone.
- **System time is the copy.** The run spends 30.6 s per run in the kernel.
  `UFFDIO_COPY` accounts for about 25 s of it: 297k pages per pass at 2.55
  us/page (#22). The bound assumes reading is free of CPU, but this copy
  shares the 4 vCPUs with llama.cpp's 4 compute threads.
- **Extra user time.** Compute alone takes about 19 s of user time per run;
  LayerPager's runs take 61 s.

`scripts/bench/threads_ab.sh 4 3` (`results/threads_ab_50.csv`) tests this.
It ran 4 interleaved rounds at 50% with llama.cpp's `-t 4` and `-t 3`, plus
compute-only runs at each count. All runs were valid and produced the
reference output.

| | LayerPager ms/token | LayerPager user / system s | compute only ms/token |
|---|---|---|---|
| `-t 4` | 749 | 58.8 / 31.2 | 149 |
| `-t 3` | **552** | 32.8 / 32.7 | 164 |

With one fewer compute thread, LayerPager is **1.36x faster** (faster in all
4 rounds), even though compute alone gets slower. Its user time drops by 26 s
while system time stays the same. So most of the extra user time comes from
the fourth compute thread contending with the pager's threads for the vCPUs.
The likely mechanism is ggml's threads spin-waiting while a sibling is blocked
in a fault or descheduled. That is inferred from the drop, not traced.

The matrix keeps `-t 4` for every config, so the comparison stays the same
command. The `-t 3` result is a finding about the pager's cost, not a change
to the matrix.

**A tighter bound for this design.** A pager that copies pages in has to pay
for the copy on the same vCPUs. Compute (about 0.56 CPU-s per pass) plus the
copy (0.76 CPU-s per pass), spread perfectly over 4 vCPUs, is about **330
ms/token**. LayerPager reaches 552 ms at `-t 3` and 781 ms at `-t 4` (749 in
the A/B) on a noisy host. The rest is the copy competing with compute, plus
the I/O LayerPager does beyond an ideal pager: it reads 1,161 MiB per pass,
not 931, because only 697 MiB of its 875 MiB budget is pinned layers.

Ways to close the gap, for the report's future work:
- Avoid the copy. `UFFDIO_MOVE` (new in 6.8) can move anonymous pages
  instead of copying them, and `UFFDIO_CONTINUE` works on a shared-memory
  page cache.
- Leave the pager a vCPU (`-t 3`), or pin its threads.
- Pin more of the budget, to read less per pass.

## Two models, one memory budget (#26)

**Setup.** `scripts/bench/run_shared.sh` runs two llama.cpp processes in one
cgroup, under a cap on both together: 25, 50 or 75% of the two model files.
- The second model is a byte-identical copy of the first
  (`models/<name>.copy.gguf`, made on the first call). It's a separate file, so
  the processes share no page cache: for memory they are two different 2 GB
  models. Both keep the same compute, so their output can still be checked
  against the reference.
- Each process runs baseline 1's command with `-t 2`, so 4 threads in total,
  as in the matrix. Output at `-t 2` is identical to the `-t 4` reference.
- LayerPager gives each process #21's settings for half the cap; at 50%, each
  gets the same 875M budget as the single-model 50% runs. The two pagers don't
  coordinate. Each one stays inside its own budget.
- 5 runs per cell, cold cache each, shuffled per round like the matrix. Run
  2026-11-15 23:13 to 2026-11-16 00:08 on the same VM (`results/shared_env.txt`).

`scripts/analysis/summarize_shared.py --collect results/raw/shared` writes:
- `results/shared_runs.csv`: one row per run, both processes as `a_*` / `b_*`
- `results/shared_tokens.csv`: every pass, 2,970 rows
- `results/shared_summary.csv`: median, IQR and min/max per (config, cap,
  metric)
- `results/plots/shared_latency.png`

**Validity:** all 45 runs exited 0 with no OOM kill, both processes produced
the reference text, and every cgroup peak was within the cap.

Medians of the 5 runs (per-process numbers pool both processes, so n = 10):

| cap (both files) | config | each process, ms/token | each, tok/s | pair, tok/s | GiB read | peak MiB |
|---|---|---|---|---|---|---|
| 25% (1,003 MiB) | mmap | 2,840 | 0.35 | 0.70 | 122.5 | 1,003 |
| 25% | madvise | 2,338 | 0.43 | 0.85 | 102.8 | 1,003 |
| 25% | layerpager | **1,235** | 0.81 | **1.62** | 103.2 | 892 |
| 50% (2,007 MiB) | mmap | 2,755 | 0.36 | 0.73 | 122.4 | 2,007 |
| 50% | madvise | 2,446 | 0.41 | 0.82 | 113.8 | 2,007 |
| 50% | layerpager | **1,007** | 0.99 | **1.98** | 74.8 | 1,798 |
| 75% (3,011 MiB) | mmap | 2,796 | 0.36 | 0.72 | 120.1 | 3,011 |
| 75% | madvise | 1,920 | 0.52 | 1.04 | 83.0 | 3,011 |
| 75% | layerpager | **675** | 1.48 | **2.96** | 45.8 | 2,826 |

What it shows:
- **LayerPager stays well ahead under sharing.** Per process it is 2.30x,
  2.74x and 4.14x faster than mmap and 1.89x, 2.43x and 2.84x faster than
  madvise at 25/50/75%. Even its slowest process-run beats each baseline's
  fastest by 1.61x or more.
- **The two pagers don't interfere.** LayerPager's shared runs read exactly
  twice what one model read alone (103.2, 74.8 and 45.8 GiB, against 2 x 51.6,
  2 x 37.4 and 2 x 22.9 in #23), because each pager stays inside its own
  budget.
- **madvise does interfere.** At 50% it read 113.8 GiB, against 2 x 41.8 =
  83.6 alone. That is 36% more: its read-ahead for one model evicts pages the
  other model still needs.
- **mmap and madvise fill the shared cap.** LayerPager peaks 111-208 MiB
  under it. mmap reads about 122 GiB, nearly both whole models on every pass,
  at every cap, so a bigger shared budget doesn't help it.
- **The two processes split the time evenly.** The faster / slower tok/s
  per run was at most 1.027 for LayerPager (median 1.008) and 1.033 for mmap.
  madvise was the least even: median 1.039, worst 1.20, and 1.39 in a pilot
  run.
- **Two LayerPager processes serve more than one.** At 50%, the pair produces
  1.98 tok/s, against 1.29 for one model alone with `-t 4` in #23, with the
  same memory per model. Each process is 29% slower than the single run
  (1,007 against 781 ms/token), but the box serves 1.54x the tokens. This
  fits #25: with 2 compute threads per process, the pagers' copying has more
  room on the 4 vCPUs. This is not a pure cost-of-sharing number, since the
  thread counts differ. For the baselines the pair gives 1.72x (mmap) and
  1.32x (madvise) of one model's tokens/s.
