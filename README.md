# LayerPager

**Predictive user-space paging for memory-constrained CPU inference.**
CSC 501 (Operating Systems) term project, NC State.
Team: Taylor J. Brown, Ayden P. Franklin

- **Report:** [`docs/report/report.pdf`](docs/report/report.pdf) (7 pages, LaTeX source in `docs/report/`)
- **Slides:** [`docs/slides/LayerPager.pptx`](docs/slides/LayerPager.pptx). It's a 10-minute talk with the script in the speaker notes.
- **Demo video:** [`docs/slides/demo-50pct.mp4`](docs/slides/demo-50pct.mp4)
- **Design notes:** [`docs/design.md`](docs/design.md). **Every measurement:** [`docs/experiment-plan.md`](docs/experiment-plan.md)

## The problem and the idea

When a model's weights don't fit in memory, the usual answer is to `mmap` the
weight file and let the kernel page it in. llama.cpp does this by default.
Under a memory cap it fails badly. Every token reads all the layers in the same
order, which is a loop bigger than memory and the worst case for LRU: each page
is evicted just before it's needed again. Under any cap from 25% to 75% of the
model, llama.cpp re-reads nearly the whole 2 GB model for every token and runs
**14x slower** than with no cap.

That same regularity makes the problem solvable: the next read isn't a guess.
LayerPager is a user-space pager that serves an **unmodified** llama.cpp's
weight mapping through `userfaultfd`. It knows which layer the model is in,
keeps a fixed set of layers resident, and streams the rest just in time. It
needs no root and no kernel changes.

## Results

Qwen2.5-3B (Q4_K_M, 2.0 GB) under a cgroup v2 memory cap. Each number is the
mean time per generated token, as the median of 10 cold-cache runs
([`results/summary.csv`](results/summary.csv)):

| cap (of the model) | plain mmap | mmap + madvise | LayerPager | vs mmap | vs madvise |
|---|---|---|---|---|---|
| 25% (501 MiB) | 2,413 ms | 1,852 ms | **1,202 ms** | 2.0x | 1.5x |
| 50% (1,003 MiB) | 2,364 ms | 1,619 ms | **781 ms** | 3.0x | 2.1x |
| 75% (1,505 MiB) | 2,442 ms | 1,562 ms | **570 ms** | 4.3x | 2.7x |

![Mean per-token latency vs. memory cap](results/plots/latency.png)

- **All success criteria pass at the 50% cap** ([`results/success_check.txt`](results/success_check.txt)):
  - **3.0x faster** than plain mmap on mean latency, against a target of 1.5x (95% CI 2.5-3.5x)
  - **2.1x faster** than madvise, and faster in all 100 run pairings
  - **peak memory 905.9 MiB** against the 1,003.7 MiB cap, with no OOM kills
- **Correct output:** all 90 runs generated the same text as an uncapped run.
- **Reads fall as memory grows.** mmap reads about 61 GiB per run at every cap,
  the whole model on every pass. LayerPager's reads fall from 51.6 to 37.4 to
  22.9 GiB as more layers fit, and it takes 32-140x fewer faults than mmap
  takes major faults.
- **Two models, one budget:** with two llama.cpp processes in one cgroup,
  LayerPager is **2.3-4.1x faster than mmap per process**. Its two pagers don't
  interfere: they read exactly twice what one model reads. madvise reads 36%
  more at 50%.
- **The gap left is CPU, not I/O.** LayerPager is still 6.3x the best-case
  bound, `max(compute, I/O)`. Fault waits are only 21% of a token. The cost is
  `UFFDIO_COPY` competing with llama.cpp's threads for the 4 vCPUs: with one
  fewer llama.cpp thread, LayerPager runs 1.36x faster.

The VCL host was CPU-noisy during the main runs, so every config's absolute
speed is 17-30% below earlier sessions. Disk bandwidth was unchanged and the
comparisons hold. The details are in `docs/experiment-plan.md`, "Full matrix (#23)".

## How it works

```
llama.cpp (unmodified) --loads--> model region (anonymous memory + userfaultfd, file layout)
        LD_PRELOAD shim swaps llama.cpp's mmap of the model for this region
              | missing-page fault                        ^ UFFDIO_COPY
              v                                           |
        fault handler --"entered layer u"--> policy --> 3 prefetch workers
              ^                                  \           ^
              |                                   `--> evict (MADV_DONTNEED)
              +------- GGUF file, O_DIRECT reads in 4 MiB chunks ---+
```

- **Hooking (`lp_shim.c`):** an `LD_PRELOAD` shim catches llama.cpp's `mmap`
  of the model, matched by device and inode. It returns a region with the
  file's size and layout, and drops `MAP_POPULATE`.
- **Fault path (`lp_fault.c`, `lp_io.c`):** a handler thread reads the missing
  4 MiB chunk with `O_DIRECT`, so the page cache never holds a second copy, and
  installs it with `UFFDIO_COPY`. It uses user-mode-only `userfaultfd`, so no
  root is needed.
- **Tripwires (`lp_gguf.c`, `layerpager.c`):** one page per layer is kept
  missing on purpose, the page that only the layer's first operation reads. A
  fault on it means "the model just entered this layer". Tracking is exact:
  33 passes x 37 units, every run.
- **Resident set (`lp_policy.c`):** the bytes read per token are all the
  weights minus those kept across tokens, so the policy pins the output layer
  plus as many layers as fit, spread evenly. The other layers are streamed and
  evicted as soon as the model moves past them.
- **Prefetch (`lp_prefetch.c`):** 3 worker threads load the next streamed layer
  while the model computes. Each fill claims its pages atomically, so no page is
  read twice.
- **Budget:** the pager enforces `LP_BUDGET` itself. Swap is off in the cgroup,
  so going over the cap would be an OOM kill.

## Setup at a glance

| Item | Choice |
|---|---|
| Machine | Course VCL VM: Ubuntu 24.04.2, stock kernel 6.8.0-54-generic, 4 vCPU, 7.8 GiB RAM |
| Workload | llama.cpp (submodule, `8ca4060b7`), `llama-completion`, Qwen2.5-3B-Instruct Q4_K_M (2,104,932,768 bytes, 36 layers), fixed prompt, 32 tokens, `-t 4` |
| Memory cap | cgroup v2 `memory.max` at 25 / 50 / 75% of the model file, swap off (`scripts/bench/run_limited.sh`) |
| Baselines | (1) plain mmap; (2) mmap + `MADV_SEQUENTIAL` + whole-file `MADV_WILLNEED` (`build/libmadvise_shim.so`) |
| Ours | `build/liblayerpager.so`, with settings tuned per cap (#21) |
| Fairness | the same binary and arguments for every config, a cold cache every run, 10 shuffled runs per cell, and output checked against an uncapped reference |

## Quick start (on the VCL VM)

```bash
git clone --recurse-submodules <repo-url>
cd csc501-layerpager
scripts/env/setup_vm.sh             # apt packages
scripts/env/check_env.sh            # kernel, cgroup v2, userfaultfd status
scripts/env/build_llama.sh          # build llama.cpp, CPU only (~9 min)
scripts/env/get_model.sh            # download Qwen2.5-3B (see --list)
make                                # the pager, the baselines' shims, tools and tests
scripts/bench/demo.sh -l 50 -n 16   # plain mmap vs LayerPager under a 50% cap (~1 min)
```

Keep `models/` and the llama.cpp build on the VM's local disk, not the NFS
drive (`docs/experiment-plan.md`, "VM"). VCL wipes the local disk when a
reservation ends, so after a new reservation, run the build and download steps
again.

## Running LayerPager

Use the same `llama-completion` command as plain mmap, with the pager
preloaded. llama.cpp must map the model: pass `--load-mode mmap` and
`--no-repack`. For a 50% cap:

```bash
scripts/bench/run_limited.sh 50% env \
  LD_PRELOAD=$PWD/build/liblayerpager.so \
  LP_MODEL=models/qwen2.5-3b-instruct-q4_k_m.gguf \
  LP_BUDGET=875M LP_PREFETCH_DEPTH=1 LP_IO_THREADS=3 LP_IO_CHUNK=4M \
  third_party/llama.cpp/build/bin/llama-completion \
    -m models/qwen2.5-3b-instruct-q4_k_m.gguf -p "The operating system kernel is responsible for" \
    -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap
```

Settings:

- **`LP_BUDGET`:** the cap minus about 125 MiB for llama.cpp's own memory:
  `375M` / `875M` / `1375M` at 25 / 50 / 75%.
- **`LP_PREFETCH_DEPTH`:** `1`, or `2` at 75%.
- **Optional:** `LP_TRIPWIRES=0` turns off layer tracking, and `LP_TRACE=<file>`
  writes the layer-entry log.

At exit the pager prints its stats to stderr: faults, bytes read, stall time,
evictions and peak resident memory.

## Reproducing the results

```bash
scripts/bench/run_matrix.sh                                      # 3 configs x 3 caps x 10 runs (~1.5 h)
scripts/analysis/collect_runs.py --tokens results/tokens_matrix.csv > results/runs.csv
scripts/analysis/summarize.py                                    # results/summary.csv, results/plots/
scripts/analysis/check_success.py > results/success_check.txt    # the success criteria
scripts/bench/threads_ab.sh 4 3 > results/threads_ab_50.csv      # -t 4 vs -t 3 (CPU-bound check)
scripts/bench/run_shared.sh -n 5                                 # two models, one budget (~1 h)
scripts/analysis/summarize_shared.py --collect results/raw/shared
cd docs/report && latexmk -pdf report.tex                        # the report
python3 docs/slides/build_deck.py                                # the slides (needs python-pptx)
```

- **Raw per-run folders** (`results/raw/`) are git-ignored. The committed CSVs
  hold every run's metrics and every forward pass.
- **The tools:** `scripts/bench/README.md` documents each benchmark tool, and
  `docs/report/README.md` and `docs/slides/README.md` cover their builds,
  figures and demo video.

## Tests

`make` builds a test per pager component. Each takes the real model file. The
layer, eviction and prefetch tests drive the pager with a simulated model that
reads the file the way llama.cpp does:

```bash
./build/uffd_check                                   # userfaultfd works here (#2)
M=models/qwen2.5-3b-instruct-q4_k_m.gguf
./build/lp_io_test $M                                # O_DIRECT reader (#16)
./build/lp_open_test $M                              # region setup (#14)
./build/lp_fault_test $M                             # fault handler, budget (#15, #17)
./build/lp_layer_test $M results/tensor_map_qwen2.5-3b.csv   # tripwires (#18)
./build/lp_evict_test $M                             # resident set, eviction (#20)
./build/lp_prefetch_test $M                          # prefetch (#19)
scripts/bench/check_identical.sh 50% 875M            # same output as plain mmap, under a cap
```

## Repo layout

```
src/pager/          LayerPager: shim, region, fault handler, O_DIRECT reader, GGUF parser,
                    eviction policy, prefetch
src/tools/          baselines (baseline_mmap, madvise_shim), token_timer, mmap_trace,
                    uffd_check, and the pager's tests (lp_*_test, simulated model in lp_sim.h)
scripts/env/        VM setup, llama.cpp build, model download, environment checks
scripts/bench/      cgroup cap, cache dropping, matrix runner, tuning, two-model runner,
                    thread A/B, demo and its recorder (see scripts/bench/README.md)
scripts/analysis/   GGUF layer map, run collection, summaries and plots, success check,
                    bpftrace fault-path tracing
scripts/kernel/     course kernel build steps (unused: everything ran on the stock kernel)
kernel/patches/     kernel patch files (none needed)
third_party/        llama.cpp (git submodule)
models/             GGUF weights (git-ignored, download with scripts/env/get_model.sh)
results/            committed CSVs, plots and environment records; raw/ is git-ignored
docs/               proposal, design notes, experiment plan, report/, slides/
```

## Custom kernel (not needed)

All results use the stock `6.8.0-54-generic` kernel, and LayerPager needs no
kernel changes. The kernel-side view of the fault path (#22) came from
bpftrace `fentry`/`fexit` probes on the stock kernel
(`scripts/analysis/trace_faults.sh`). The course's custom-kernel steps are
still in `scripts/kernel/` (`get_kernel.sh`, `build_kernel.sh`,
`install_kernel.sh`, `save_patch.sh`, `uninstall_kernel.sh`), with any patches
in `kernel/patches/`.

## Who did what

- **Taylor:** the pager (userfaultfd region, fault handler, O_DIRECT reader,
  layer tracking, eviction policy, prefetch, tuning), the best-case bound,
  and the kernel tracing
- **Ayden:** the baselines (plain mmap, madvise), the cgroup limits and the
  benchmarking scripts (per-token timing, run metrics, the matrix runner)
- **Both:** experiments, analysis, report and slides

## Workflow

- Work happens on branches named `<issue#>-short-name`, merged by pull request.
- Every PR links its issue (`Closes #12`).
- Each issue title starts with its owner: `[Taylor]`, `[Ayden]`, or `[Both]`.
- Issues are numbered in the order the work should happen.
