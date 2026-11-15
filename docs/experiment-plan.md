# Experiment plan

| Factor | Levels |
|--------|--------|
| Config | plain mmap, mmap + madvise, LayerPager |
| Memory limit | 25%, 50%, 75% of model size (plus unlimited as reference) |
| Runs | at least 10 per cell, cold cache each run |

Metrics per run: mean and p99 per-token latency, tokens/sec, major faults,
bytes read from storage, peak memory (cgroup memory.peak).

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
