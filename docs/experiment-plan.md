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

## Baseline 1: plain mmap (#7)

Stock llama.cpp with default mmap loading. Run with `build/baseline_mmap <pct>%`
(source `src/tools/baseline_mmap.c`), which drops caches and runs:

```
scripts/bench/run_limited.sh <pct>% third_party/llama.cpp/build/bin/llama-completion \
  -m models/qwen2.5-3b-instruct-q4_k_m.gguf -p 'The operating system kernel is responsible for' \
  -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap
```

This llama.cpp version has no `--no-mmap` / `--mlock`; loading is set by
`--load-mode` (default `auto` = mmap). We pass `--load-mode mmap` explicitly.
The modes `none`, `mlock`, `mmap+mlock` and `dio` must not be used for this
baseline.

First run at 50% (cold cache): 0.54 tok/s eval, 207,764 major faults,
`memory.peak` 1003 MiB (within the cap), no OOM. Generated text is identical
to the #4 run with the same seed.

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
