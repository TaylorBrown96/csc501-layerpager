# LayerPager

**Predictive user-space paging for memory-constrained CPU inference.**
CSC 501 (Operating Systems) term project, NC State.
Team: Taylor J. Brown, Ayden P. Franklin

## The idea

When a model's weights don't fit in memory, the usual trick is to `mmap` the
weight file and let the kernel page it in. Under memory pressure the kernel
guesses badly: it doesn't know the layer order, so it evicts weights that are
about to be used and keeps ones that won't be touched until the next pass.

But a model reads its layers in the **same order every pass**. LayerPager uses
`userfaultfd` to handle page faults in user space. When the model reaches layer
`i`, the pager loads layer `i+1` (and `i+2` if there's room) in the background
and drops layer `i-1` with `MADV_DONTNEED`, so I/O overlaps compute and memory
stays under the limit.

## Setup at a glance

| Item       | Choice |
|------------|--------|
| Machine    | Course VCL VM, Ubuntu 24.04, Linux 6.8 (6.8.0-54-generic), x86-64, 4 vCPU, 4 to 8 GB RAM |
| Workload   | llama.cpp, small 4-bit quantized GGUF model (about 1 to 2 GB), CPU only |
| Memory cap | cgroup v2 `memory.max` at 25%, 50%, 75% of model size |
| Baselines  | (1) plain mmap, (2) mmap + `MADV_SEQUENTIAL` / `MADV_WILLNEED` |
| Ours       | anonymous region + userfaultfd, `UFFDIO_COPY` from `O_DIRECT` reads, layer-aware prefetch/evict |

## Metrics

Per-token latency (mean and p99), tokens/sec, major page faults, bytes read
from storage, peak memory. At least 10 runs per (config, limit); report median
and spread. Also report the best-case bound per pass: `max(compute time, I/O time)`.

**Success:** at a 50% limit, LayerPager is at least **1.5x** faster than plain
mmap on mean latency, beats the madvise baseline, and stays within the limit.

## Repo layout

```
src/pager/          LayerPager library (Taylor)
src/tools/          small standalone tools (uffd feasibility check)
scripts/env/        VM setup, llama.cpp build, model download, env checks
scripts/bench/      cgroup limits, cache dropping, benchmark runners (Ayden)
scripts/analysis/   GGUF layer map, result parsing, plots
scripts/kernel/     class kernel build steps (optional, for fault-path tracing)
kernel/patches/     our kernel changes as patch files
third_party/        llama.cpp (git submodule)
models/             GGUF weights (git-ignored, download locally)
results/            raw logs (git-ignored) and summarized CSV/plots
docs/               proposal, design notes, final report
```

## Quick start (on the VCL VM)

```bash
git clone --recurse-submodules <repo-url>
cd csc501-layerpager
scripts/env/setup_vm.sh             # apt packages (project + kernel toolchain)
scripts/env/check_env.sh            # kernel, cgroup v2, userfaultfd status
make && ./build/uffd_check          # week-1 userfaultfd feasibility test
scripts/env/build_llama.sh          # build llama.cpp, CPU only
scripts/env/get_model.sh            # download the model (see --list)
python3 scripts/analysis/gguf_layers.py models/<model>.gguf   # layer byte ranges
```

## Custom kernel (optional)

The main results run on the stock `6.8.0-54-generic` kernel. If we need
tracing in the page fault path, these scripts follow the class guide
("How to build and boot your own Linux kernel"):

```bash
scripts/kernel/get_kernel.sh        # download 6.8 to ~/linux-6.8, VM config, apply our patches
# edit files in ~/linux-6.8
scripts/kernel/build_kernel.sh      # make -j in a screen session, log in ~/build.log
scripts/kernel/install_kernel.sh    # free /boot, modules_install, install, check files
sudo reboot                         # then: uname -r  ->  6.8.0-csc501
scripts/kernel/save_patch.sh        # save your kernel edits to kernel/patches/csc501.patch
scripts/kernel/uninstall_kernel.sh  # remove the custom kernel
```

The kernel source is never committed. Only our changes are, as patch files
in `kernel/patches/`, so both of us can rebuild the same kernel.

## Who does what

- **Taylor:** pager core (userfaultfd, fault handler, O_DIRECT reads) and the
  prefetch / eviction policy
- **Ayden:** baselines, cgroup limits, benchmarking scripts
- **Both:** experiments, analysis, report

## Workflow

- Work happens on branches named `<issue#>-short-name`, merged by pull request.
- Every PR links its issue (`Closes #12`).
- Each issue title starts with its owner: `[Taylor]`, `[Ayden]`, or `[Both]`.
- Issues are numbered in the order the work should happen.
