# LayerPager: Predictive User-Space Paging for Memory-Constrained CPU Inference

CSC 501 (Operating Systems) term project, NC State.

**Team:** Taylor J. Brown, Ayden P. Franklin

- **Report:** [`docs/report/report.pdf`](docs/report/report.pdf)
- **Slides:** [`docs/slides/LayerPager.pptx`](docs/slides/LayerPager.pptx). It's a 10-minute talk with the script in the speaker notes.
- **Demo video:** [`docs/slides/demo-50pct.mp4`](docs/slides/demo-50pct.mp4)

**Contents:** [Overview](#overview) · [Your code](#your-code) ·
[Dependencies](#dependencies) · [System](#system) · [Build](#build) ·
[Run](#run) · [Figures and tables](#figures-and-tables) ·
[Reproducing the experiments](#reproducing-the-experiments) ·
[Results](#results) · [How it works](#how-it-works) ·
[Repo layout](#repo-layout) · [Team contributions](#team-contributions)

## Overview

When a model's weights don't fit in memory, the usual answer is to `mmap` the
weight file and let the kernel page it in, which is what llama.cpp does by
default. Under a memory cap this fails badly. Every token reads all the layers
in the same order, a loop bigger than memory, which is the worst case for LRU:
each page is evicted just before it's needed again. Under any cap from 25% to
75% of the model, llama.cpp re-reads nearly the whole 2 GB model for every
token and runs **14x slower** than with no cap.

**LayerPager** is a user-space pager that serves an **unmodified** llama.cpp's
weight mapping through `userfaultfd`. It knows which layer the model is in,
keeps a fixed set of layers resident, and streams the rest just in time. It
needs no root and no kernel changes. Under a cgroup memory cap it is **2.0-4.3x
faster than plain mmap** and **1.5-2.7x faster than mmap + madvise**, and it
stays under the cap.

## Your code

**What we built on.** Everything we built sits next to existing software. We
changed none of it:

| Existing code | Version | How we use it | Changed? |
|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | commit `8ca4060b7` (git submodule at `third_party/llama.cpp`) | the inference engine we page for; we run its `llama-completion` binary | **No.** LayerPager hooks it from outside with `LD_PRELOAD` |
| Linux kernel | Ubuntu's stock `6.8.0-54-generic` | `userfaultfd`, cgroup v2, `O_DIRECT` | **No.** No custom kernel or patches were needed |
| Qwen2.5-3B-Instruct, Q4_K_M GGUF | sha256 `626b4a66…5c62d` | the model (downloaded, not in the repo) | No |
| NC State slide template | from the course | `docs/slides/ncstate-template.potx` | No |

**Files we wrote.** Everything else in the repo is ours:

| Path | What it is |
|---|---|
| `src/pager/` | **LayerPager itself**: `lp_shim.c` (the `LD_PRELOAD` hook), `layerpager.c` (the region and tripwires), `lp_fault.c` (the fault handler), `lp_io.c` (the `O_DIRECT` reader), `lp_gguf.c` (the GGUF layer parser), `lp_policy.c` (the resident set and eviction), `lp_prefetch.c` (the prefetch workers) |
| `src/tools/` | the madvise baseline (`madvise_shim.c`), per-token timer (`token_timer.c`), mapping tracer (`mmap_trace.c`), `uffd_check.c`, and one test per pager component (`lp_*_test.c`, with a simulated model in `lp_sim.h`) |
| `scripts/env/`, `setup.sh` | setup: packages, llama.cpp build, model download, checks |
| `scripts/bench/` | the cgroup cap, cache dropping, experiment runners, tuning, demo (see [`scripts/bench/README.md`](scripts/bench/README.md)) |
| `scripts/analysis/` | collecting runs, summaries, figures, success check, bpftrace fault tracing |
| `docs/report/`, `docs/slides/build_deck.py` | the report, its Figure 1 source, and the script that builds the slides |
| `Makefile`, `requirements.txt` | the build, and the Python packages for figures and slides |

`scripts/kernel/` and `kernel/patches/` follow the course's custom-kernel
steps. They are **unused**: every result ran on the stock kernel.

## Dependencies

**Setup script:** on a fresh Ubuntu 24.04 machine, this one command installs
everything, builds llama.cpp, downloads the model and builds LayerPager (about
15 minutes, most of it the llama.cpp build):

```bash
git clone --recurse-submodules <repo-url> csc501-layerpager
cd csc501-layerpager
bash setup.sh            # add --docs to also install what the report and slides need
```

`setup.sh` runs these steps in order. Each one can also be run on its own:

| Step | Script | What it installs or does |
|---|---|---|
| 1 | `scripts/env/setup_vm.sh` | apt: `build-essential` (gcc 13), `cmake` (3.28), `git`, `curl`, `python3` (3.12), `python3-matplotlib`, `time`, `fio`, and the kernel build tools from the course guide. `perf` is optional |
| 2 | `scripts/env/build_llama.sh` | builds llama.cpp at commit `8ca4060b7`, CPU only, into `third_party/llama.cpp/build/` (it fetches the submodule if needed, or clones llama.cpp if the repo came as a zip) |
| 3 | `scripts/env/get_model.sh` | downloads Qwen2.5-3B-Instruct Q4_K_M (2.0 GB) from Hugging Face into `models/` and checks its sha256 |
| 4 | `make` | builds LayerPager, the baselines, tools and tests into `build/` |
| 5 | `scripts/env/check_env.sh`, `build/uffd_check` | checks the kernel, cgroup v2 and that `userfaultfd` works |
| `--docs` | `scripts/env/setup_docs.sh` | a Python venv at `.venv/` with [`requirements.txt`](requirements.txt): matplotlib, python-pptx, and pyte, imageio-ffmpeg and Pillow for the demo video; and LaTeX (`texlive-latex-recommended`, `-latex-extra`, `-fonts-recommended`, `latexmk`) for the report's Figure 1 |

**System requirements:**

- **Linux 5.11 or newer**, for user-mode-only `userfaultfd`
  (`UFFD_USER_MODE_ONLY`); tested on 6.8. The pager needs **no root**, and
  `vm.unprivileged_userfaultfd` can stay `0`.
- **cgroup v2** (the default on Ubuntu 22.04 and newer), for the memory caps.
- **sudo**, for the benchmark harness only: `run_limited.sh` creates the capped
  cgroup and `drop_caches.sh` empties the page cache before each run.
- Disk space for the 2 GB model and the llama.cpp build, plus another 2 GB if
  you run the two-model experiment (it makes a copy of the model). On the
  course VCL VM, keep `models/` and the build on the local disk, not the NFS
  drive. VCL wipes the local disk when a reservation ends, so re-run
  `bash setup.sh` after a new reservation.
- `bpftrace` only for the kernel fault trace: `sudo apt install bpftrace`.

## System

All results were measured on this machine (recorded by
`scripts/bench/record_env.sh` in [`results/matrix_env.txt`](results/matrix_env.txt)):

| | |
|---|---|
| Machine | NC State VCL virtual machine (**VM**, KVM hypervisor) |
| CPU | Intel Xeon (Skylake, IBRS), **4 vCPUs** |
| Memory | **7.8 GiB** (7,941 MiB); 2 GiB swap, turned off inside the capped cgroup |
| Disk | local virtio disk, 97 GB ext4 (`/dev/mapper/ubuntu-root`); the model lives here |
| OS | **Ubuntu 24.04.2 LTS** |
| Kernel | **6.8.0-54-generic** (stock, unmodified); cgroup v2; THP `madvise` |

## Build

`bash setup.sh` does all of this. By hand:

```bash
scripts/env/build_llama.sh   # llama.cpp first: make needs its headers for the token timer
make                         # everything into build/
make clean                   # remove build/
```

`make` builds:

| Output | What it is |
|---|---|
| `build/liblayerpager.so` | **LayerPager**, loaded into llama.cpp with `LD_PRELOAD` |
| `build/libmadvise_shim.so` | baseline 2: mmap + `MADV_SEQUENTIAL` + `MADV_WILLNEED` |
| `build/libtoken_timer.so` | times every forward pass (used by the experiment runners) |
| `build/mmap_trace.so`, `build/baseline_mmap`, `build/uffd_check` | tracing and checking tools |
| `build/lp_*_test` | one test per pager component (see [Tests](#tests)) |

## Run

**Quickest: the demo (about 1 minute).** It runs the same llama.cpp command under
a 50% memory cap, first on plain mmap and then on LayerPager, each from a cold
cache, then prints tokens/s, peak memory and whether the outputs match:

```bash
scripts/bench/demo.sh -l 50 -n 16
```

**One LayerPager run.** Use the same `llama-completion` command as plain mmap,
with the pager preloaded. llama.cpp must map the model, so pass
`--load-mode mmap` and `--no-repack`. For a 50% cap:

```bash
scripts/bench/run_limited.sh 50% env \
  LD_PRELOAD=$PWD/build/liblayerpager.so \
  LP_MODEL=models/qwen2.5-3b-instruct-q4_k_m.gguf \
  LP_BUDGET=875M LP_PREFETCH_DEPTH=1 LP_IO_THREADS=3 LP_IO_CHUNK=4M \
  third_party/llama.cpp/build/bin/llama-completion \
    -m models/qwen2.5-3b-instruct-q4_k_m.gguf -p "The operating system kernel is responsible for" \
    -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap
```

The two baselines use the same command with a different preload:

- **plain mmap:** drop the three lines from `env` to `LP_IO_CHUNK=4M`.
- **mmap + madvise:** replace those three lines with
  `env LD_PRELOAD=$PWD/build/libmadvise_shim.so MA_MODEL=models/qwen2.5-3b-instruct-q4_k_m.gguf`.

| Setting | Value |
|---|---|
| `run_limited.sh` cap | `25%`, `50%` or `75%` of the model file (or bytes, e.g. `1G`) |
| `LP_BUDGET` | the cap minus about 125 MiB for llama.cpp's own memory: `375M` / `875M` / `1375M` at 25 / 50 / 75% |
| `LP_PREFETCH_DEPTH` | `1`, or `2` at 75% |
| `LP_TRIPWIRES=0` | optional: turns off layer tracking |
| `LP_TRACE=<file>` | optional: writes the layer-entry log |

At exit the pager prints its stats to stderr: faults, bytes read, stall time,
evictions and peak resident memory. `run_limited.sh` then prints the cgroup's
peak memory, OOM kills and bytes read.

### Tests

`make` builds a test per pager component. Each takes the real model file. The
layer, eviction and prefetch tests drive the pager with a simulated model that
reads the file the way llama.cpp does:

```bash
./build/uffd_check                                   # userfaultfd works here
M=models/qwen2.5-3b-instruct-q4_k_m.gguf
./build/lp_io_test $M                                # O_DIRECT reader
./build/lp_open_test $M                              # region setup
./build/lp_fault_test $M                             # fault handler, budget
./build/lp_layer_test $M results/tensor_map_qwen2.5-3b.csv   # tripwires
./build/lp_evict_test $M                             # resident set, eviction
./build/lp_prefetch_test $M                          # prefetch
scripts/bench/check_identical.sh 50% 875M            # same output as plain mmap, under a cap
```

## Figures and tables

Every figure and table can be regenerated from the committed results in
`results/` without the VM or the model. After `bash scripts/env/setup_docs.sh`:

```bash
make figures         # summary CSVs, success check, results/plots/*.png, docs/report/figures/*.pdf
make design-figure   # Figure 1: docs/report/figure1_design.pdf
make slides          # docs/slides/LayerPager.pptx
```

**Report** ([`docs/report/report.pdf`](docs/report/report.pdf)):

| Item | Content | Produced by | From data |
|---|---|---|---|
| Figure 1 | LayerPager's structure | `docs/report/figure1_design.tex` (TikZ) | (none) |
| Figure 2 | mean latency per token vs. cap | `scripts/analysis/summarize.py --paper` → `docs/report/figures/latency.pdf` | `results/runs.csv`, `results/compute_time_matrix.txt`, `results/layer_map_qwen2.5-3b.csv` |
| Figure 3 | data read per run vs. cap | `summarize.py --paper` → `docs/report/figures/bytes_read.pdf` | `results/runs.csv`, `results/tokens_matrix.csv` |
| Table 1 | main matrix (ms/token, tok/s, GiB read, peak MiB) | `summarize.py` → `results/summary.csv` (also printed) | `results/runs.csv` |
| Table 2 | success criteria at the 50% cap | `scripts/analysis/check_success.py` → `results/success_check.txt` | `results/runs.csv`, `results/summary.csv`, `results/threads_ab_50.csv` |
| Table 3 | 4 vs. 3 llama.cpp threads | `scripts/bench/threads_ab.sh` → `results/threads_ab_50.csv` | (measured on the VM) |
| Table 4 | two models, one cap | `scripts/analysis/summarize_shared.py` → `results/shared_summary.csv` (also printed) | `results/shared_runs.csv`, `results/shared_tokens.csv` |

A few numbers in the report's text come from elsewhere: fault counts and peak
memory are in `results/summary.csv`, and the 2.55 µs per `UFFDIO_COPY` page
is from the bpftrace fault trace (`scripts/analysis/trace_faults.sh` →
`results/fault_trace_*.txt`). [`docs/report/README.md`](docs/report/README.md)
lists the rest. The same scripts also draw plots that aren't in the report
(faults, peak memory, p99, two-model latency), in `results/plots/`.

**Slides:** `docs/slides/build_deck.py` draws every chart as a native
PowerPoint chart from `results/summary.csv`, `results/shared_summary.csv` and
`results/threads_ab_50.csv`. Slide 8's video was recorded and rendered by
`scripts/bench/record_demo.py` from `results/demo_50pct.cast` (see
[`docs/slides/README.md`](docs/slides/README.md)).

## Reproducing the experiments

These re-measure everything on the VM and overwrite the committed results.
Run them after `bash setup.sh`:

```bash
scripts/bench/run_matrix.sh                                      # 3 configs x 3 caps x 10 runs (~1.5 h)
scripts/analysis/collect_runs.py --tokens results/tokens_matrix.csv > results/runs.csv
scripts/bench/compute_time.sh -r 10 > results/compute_time_matrix.txt  # compute time, no cap: the bound
scripts/bench/threads_ab.sh 4 3 > results/threads_ab_50.csv      # Table 3
scripts/bench/run_shared.sh -n 5                                 # two models, one budget (~1 h)
scripts/analysis/summarize_shared.py --collect results/raw/shared
for c in mmap layerpager; do for l in 25% 50% 75%; do
  scripts/analysis/trace_faults.sh $c $l; done; done             # kernel fault trace (needs bpftrace)
make figures slides                                              # regenerate every figure and table
```

**Raw data.** Each run writes a folder under `results/raw/` (git-ignored) with
its command, output, logs and per-pass timings. The
committed CSVs hold everything the figures need: one row per run
(`results/runs.csv`, `results/shared_runs.csv`) and one row per forward pass
(`results/tokens_matrix.csv`, `results/shared_tokens.csv`). Re-running the
commands above regenerates `results/raw/`.
[`docs/experiment-plan.md`](docs/experiment-plan.md) records every measurement
in more detail, and [`docs/design.md`](docs/design.md) the design decisions.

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

**Fairness.** All three configs run the same binary and arguments and differ
only in what is preloaded. Every run starts from a cold cache, each cell has 10
runs in shuffled order, and every run's output is checked against an uncapped
reference.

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

## Repo layout

```
setup.sh            one-shot setup (packages, llama.cpp, model, build, checks)
Makefile            build; also `make figures`, `make design-figure`, `make slides`
requirements.txt    Python packages for figures, slides and the demo video
src/pager/          LayerPager: shim, region, fault handler, O_DIRECT reader, GGUF parser,
                    eviction policy, prefetch
src/tools/          baselines (baseline_mmap, madvise_shim), token_timer, mmap_trace,
                    uffd_check, and the pager's tests (lp_*_test, simulated model in lp_sim.h)
scripts/env/        VM setup, llama.cpp build, model download, environment checks, docs setup
scripts/bench/      cgroup cap, cache dropping, matrix runner, tuning, two-model runner,
                    thread A/B, demo and its recorder (see scripts/bench/README.md)
scripts/analysis/   GGUF layer map, run collection, summaries and plots, success check,
                    bpftrace fault-path tracing
scripts/kernel/     course custom-kernel steps (unused: everything ran on the stock kernel)
kernel/patches/     kernel patch files (none needed)
third_party/        llama.cpp (git submodule, commit 8ca4060b7)
models/             GGUF weights (git-ignored; scripts/env/get_model.sh downloads them)
results/            committed CSVs, plots and environment records; raw/ is git-ignored
docs/               proposal, design notes, experiment plan, report/, slides/
```

## Team contributions

| Member | Contributions |
|---|---|
| Taylor J. Brown | the pager: userfaultfd region, fault handler, O_DIRECT reader, layer tracking, eviction policy, prefetch, tuning; the best-case bound; the kernel fault tracing |
| Ayden P. Franklin | the baselines (plain mmap, madvise); the cgroup limits; the benchmarking scripts (per-token timing, run metrics, the matrix runner) |
| Both | experiments, analysis, report and slides |
