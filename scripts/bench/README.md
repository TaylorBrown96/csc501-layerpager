# Benchmark scripts

Owner: Ayden (with Taylor on experiment runs)

| Script | What it does |
|--------|--------------|
| `check_identical.sh` | checks that llama.cpp generates the same text on LayerPager as on plain mmap, optionally under a cap (#17) |
| `drop_caches.sh`   | cold-cache reset before every run |
| `run_limited.sh`   | runs a command under a cgroup v2 memory cap and reports what the cgroup saw |
| `verify_limit.sh`  | checks that the cap is really enforced (run once per VM) |
| `io_bandwidth.sh`  | measures how fast the model file can be read (fio, O_DIRECT and buffered): the I/O half of the best-case bound (#12) |
| `compute_time.sh`  | measures generation ms/token with no cap and a warm cache: the compute half of the best-case bound (#12) |
| `build/baseline_mmap` | baseline 1 (#7): one cold-cache plain-mmap llama.cpp run under a cap. Source in `src/tools/baseline_mmap.c`, built by `make` |
| `build/libmadvise_shim.so` | baseline 2 (#8): `LD_PRELOAD` shim adding `MADV_SEQUENTIAL` + `MADV_WILLNEED` to the plain mmap. Source in `src/tools/madvise_shim.c`, built by `make` |
| `build/libtoken_timer.so` | per-token latency (#9): `LD_PRELOAD` shim that times every forward pass and writes a CSV; `scripts/analysis/token_stats.py` turns it into mean / p99 / tokens/sec. Source in `src/tools/token_timer.c` |
| `run_matrix.sh`    | the experiment matrix (#11): configs x limits x N cold-cache runs, one folder per run under `results/raw/`, resumable |
| `demo.sh`          | live demo for the slides (#28): the same command under one cap on plain mmap, then LayerPager, with tokens printing as they're generated and a summary line each |
| `record_demo.py`   | records a command in a pseudo-terminal with its timing and renders it to a 1280x720 MP4: the slides' demo video (#28). Needs `pyte imageio-ffmpeg pillow` |
| `run_shared.sh`    | two models sharing one memory budget (#26): two llama.cpp processes in one cgroup, each on its own copy of the model, x configs x caps (percent of both files). Collect with `scripts/analysis/summarize_shared.py --collect results/raw/shared` |
| `threads_ab.sh`    | interleaved A/B of llama.cpp thread counts (`-t`) on one config under one cap, plus compute-only runs: shows whether a config is CPU-bound (#25). `scripts/bench/threads_ab.sh 4 3 > results/threads_ab_50.csv` |
| `record_env.sh`    | prints what a run happened on: VM, kernel, memory, cgroup controllers, llama.cpp and repo commits, model sha256, shim builds (#23). `-q` skips the sha256 |

Configs: `mmap`, `madvise` (MADV_SEQUENTIAL + MADV_WILLNEED), `layerpager`.
Limits: 25%, 50%, 75% of the model file size.

## run_matrix.sh

```bash
make                                         # the shims and the timer
scripts/bench/run_matrix.sh -d               # dry run: print the order and every command
scripts/bench/run_matrix.sh                  # 3 configs x 25/50/75% x 10 runs (about 2 h)
scripts/bench/run_matrix.sh -n 3 -c "mmap layerpager" -l 50   # a subset
scripts/analysis/collect_runs.py > results/runs.csv           # one row per finished run
scripts/analysis/collect_runs.py --tokens results/tokens_matrix.csv > results/runs.csv  # plus every pass
```

Options: `-n RUNS` (default 10), `-c CONFIGS` (`mmap madvise layerpager`),
`-l LIMITS` (percents, default `25 50 75`), `-o DIR` (default `results/raw`),
`-S SEED` (run order, default 501), `-d` (dry run).

Every run drops the page cache, then runs the baseline 1 `llama-completion`
command under `run_limited.sh <limit>%` with `build/libtoken_timer.so`
preloaded. The configs differ only in what else is preloaded:

| Config | Preloaded | Settings |
|---|---|---|
| `mmap` | timer only | none |
| `madvise` | `libmadvise_shim.so` | `MA_MODEL`, shim defaults (#8) |
| `layerpager` | `liblayerpager.so` | tuned per cap (#21): `LP_BUDGET` = cap - 125 MiB rounded down to 25 MiB (375M / 875M / 1375M), `LP_PREFETCH_DEPTH` 1, or 2 at 75%, `LP_IO_THREADS=3 LP_IO_CHUNK=4M` |

Each run gets `DIR/<config>/<limit>/<run>/`, e.g. `results/raw/madvise/50/03/`:

| File | What |
|---|---|
| `cmd.txt` | the exact command, shell-quoted |
| `out.txt` | the generated text |
| `log.txt` | stderr: llama.cpp, the shims' stats lines, `time -v`, the `run_limited` summary |
| `tokens.csv` | one row per forward pass (#9) |
| `metrics.txt` | `key: value`: `config`, `limit_pct`, `run`, `started`, the `run_limited` summary (#10), `identical`, the token stats (`mean_ms`, `p99_ms`, `tok_s`, ...) and, for `layerpager`, `lp_faults` / `lp_read_mib` from the pager's stats |
| `done` | written last; a folder without it is an unfinished run |

- **Order.** Round 1 runs every cell once, then round 2, and so on. The cells
  are shuffled within each round, differently each round but the same way
  for a given seed. Slow drift on the VM (other tenants, a warming disk) is
  spread over every config instead of hitting whichever one ran last.
- **Resume.** Run the same command again. Finished runs are skipped, and an
  unfinished run's folder is deleted and run again. Ctrl-C is safe:
  `run_limited.sh` removes its cgroup.
- **Validity.** `DIR/reference.out` is made once, from plain mmap with no
  cap, and every run's output is compared to it. A run counts (`valid` in
  `collect_runs.py`) when it exited 0, had no OOM kill and its output is
  identical. Invalid runs are flagged on the progress line (`EXIT=`, `OOM`,
  `OUTPUT-DIFFERS`).
- **Progress.** One line per run: tok/s, p99, cgroup peak, MiB read and an ETA.
- **Setup record.** Every call appends a header line and `record_env.sh`'s
  output to `DIR/env.txt`, so a matrix resumed on another VM records both.
  Copy it next to the committed results (#23: `results/matrix_env.txt`).

`scripts/analysis/collect_runs.py [--tokens FILE] [DIR]` writes one CSV row
per finished run, with every `metrics.txt` key as a column plus `valid`.
`--tokens FILE` also writes every run's `tokens.csv` into one file, with
`config`, `limit_pct` and `run` in front. `results/raw/` stays out of git, so
this is how the per-pass latencies get committed.

## check_identical.sh

```bash
make                                         # builds build/liblayerpager.so
scripts/bench/check_identical.sh             # no cap, about 30 s
scripts/bench/check_identical.sh 50% 850M    # pager run under a 50% cap with LP_BUDGET=850M
```

Runs the baseline 1 `llama-completion` command on plain mmap, then again on
LayerPager (`LD_PRELOAD=build/liblayerpager.so`). With a cap, the LayerPager
run goes through `run_limited.sh`. It prints the pager's stats line, the
timings, `run_limited`'s summary, and how many of the model's pages are in the
page cache afterwards, then compares the two outputs byte for byte. Exit 0
means they are identical.

How to run the `layerpager` config by hand:

```bash
env LD_PRELOAD=$PWD/build/liblayerpager.so LP_MODEL=models/<model>.gguf LP_BUDGET=850M \
  third_party/llama.cpp/build/bin/llama-completion -m models/<model>.gguf --load-mode mmap ...
```

`LP_BUDGET` (bytes like `850M`, or `50%` of the model file) keeps the pager's
own memory under the cap. Leave about 125 MiB of the cap for llama.cpp's own
memory: with prefetch, the cgroup peaks at about budget + 110 MiB. So use
375M / 875M / 1375M for the 25 / 50 / 75% caps.

Tuned settings per cap (#21, `docs/design.md` "Tuning"), all with
`LP_IO_THREADS=3 LP_IO_CHUNK=4M`:

| cap | `LP_BUDGET` | `LP_PREFETCH_DEPTH` |
|---|---|---|
| 25% | 375M | 1 |
| 50% | 875M | 1 |
| 75% | 1375M | 2 |

Other settings (see `src/pager/lp_shim.c`):
- `LP_IO_THREADS`: prefetch threads, default 3. `0` means no prefetch.
- `LP_PREFETCH_DEPTH`: streamed layers to prefetch ahead, default 2, as far as
  the budget allows.
- `LP_TRIPWIRES=0`: no layer tracking. That also turns off eviction and prefetch.
- `LP_TRACE=<file>`: write the layer-entry log as CSV.
- `LP_IO_CHUNK`: bytes per read, default 4M.

## run_limited.sh

```bash
scripts/bench/drop_caches.sh
scripts/bench/run_limited.sh 50% third_party/llama.cpp/build/bin/llama-completion \
  -m models/qwen2.5-3b-instruct-q4_k_m.gguf -p "The operating system kernel is responsible for" \
  -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack
```

The limit can be bytes, an IEC size (`512M`, `1.5G`), or a percent of the
model file (`50%`, computed from the main model; use `-m FILE` for another).
Every config must use the same limit form so they get the identical byte cap.

How it works:
- Makes `/sys/fs/cgroup/layerpager-<pid>` with `sudo`, sets `memory.max` to
  the limit and `memory.swap.max` to 0, moves the command into it, and runs
  it under `/usr/bin/time -v`.
- Swap is off so memory pressure shows up as page cache eviction (or an OOM
  kill), never as swapping. With swap on, the pager's anonymous memory could
  go to swap while mmap's file pages are just dropped, which isn't a fair
  comparison.
- It doesn't use `systemd-run`. A transient scope is deleted as soon as the
  command exits, so `memory.peak` can't be read afterwards, and an OOM kill
  stops the whole scope (including `time`). Systemd on the VCL VM has also hung
  (D-Bus timeouts), which would block every run.
- The cgroup is removed at the end, and on Ctrl-C.

`time -v` writes to its own file (`-o`), which is then printed to stderr, so
its lines stay where they were in the log. After it comes a summary on stderr:

| Key | Meaning |
|-----|---------|
| `limit_bytes`  | the cap actually written to `memory.max` |
| `exit_code`    | the command's exit code (137 = killed). Use this, not `time -v`'s "Exit status", which says 0 for a killed process |
| `oom_kill`     | processes OOM-killed in the cgroup (`memory.events`). Nonzero means the run is invalid |
| `max_events`   | times usage hit the cap and the kernel had to reclaim. 0 means the cap never mattered |
| `peak_bytes`, `peak_mib` | `memory.peak`: the most memory charged to the cgroup, including page cache. Report this, not RSS |
| `within_limit` | `yes` if `peak_bytes <= limit_bytes` |
| `major_faults` | major page faults of the command (`time -v`). Not comparable for LayerPager: see below |
| `minor_faults` | minor page faults (`time -v`) |
| `read_bytes`, `read_mib` | bytes the command read from storage: `time -v`'s "File system inputs" x 512, the same counter as `/proc/<pid>/io` `read_bytes`. Includes O_DIRECT reads, so it works for every config |
| `wall_s` | wall-clock seconds of the command, model load included |

`-s FILE` also writes the summary (without the `===` line) to FILE, for
scripts: `scripts/bench/run_limited.sh -s metrics.txt 50% <command>`.
The last five keys are `NA` if `time` didn't get to report.

How the metrics were checked (#10):
- **Bytes read include O_DIRECT.** A 400 MiB `dd iflag=direct` under the cap
  showed `read_bytes: 419926016` (400 MiB + 0.5 MiB for loading `dd`) with
  `peak_mib: 5`: the reads bypassed the page cache and were still counted. A
  LayerPager run at 50% showed `read_mib: 38331` against the pager's own
  `read=38313.6 MiB`. The 17 MiB difference is llama.cpp reading the GGUF
  header and loading its libraries.
- **Major faults don't count LayerPager's faults.** Its misses are
  userfaultfd faults, which the kernel doesn't count as major. The same 50% run
  showed `major_faults: 83` while the pager handled 4,732 faults. For the
  `layerpager` config, report the pager's own `faults=` from its stats line
  next to `major_faults`. Compare configs by `read_bytes`, which counts all of
  them the same way.
- **Peak memory** is `memory.peak` (#6), which also counts page cache.

The script exits with the command's exit code.

## baseline_mmap (baseline 1)

```bash
make
build/baseline_mmap 50%     # limit is passed to run_limited.sh: 50%, 1G, bytes
```

Runs `drop_caches.sh`, then `run_limited.sh <limit>` on stock
`llama-completion` with the fixed settings from `docs/experiment-plan.md`
(the `llama_args[]` array in `src/tools/baseline_mmap.c` is the recorded
command). Works from any directory.

- Writes `results/raw/mmap_<limit>_<timestamp>.tokens.csv`: one row per
  forward pass from `libtoken_timer.so` (see below), and prints its stats at the end.
- Writes `results/raw/mmap_<limit>_<timestamp>.log`. The header has the date,
  kernel, llama.cpp commit, model size, limit and a `# cmd:` line that can be
  pasted to rerun the exact command.
- When the run ends it prints llama.cpp's prompt/eval timings, major faults,
  file system inputs and the `run_limited` summary.
- Exits with the run's exit code (137 = OOM-killed, the run is invalid).

## libmadvise_shim.so (baseline 2)

```bash
make                                         # builds build/libmadvise_shim.so
scripts/bench/drop_caches.sh
scripts/bench/run_limited.sh 50% env LD_PRELOAD=$PWD/build/libmadvise_shim.so \
  MA_MODEL=models/qwen2.5-3b-instruct-q4_k_m.gguf \
  third_party/llama.cpp/build/bin/llama-completion <baseline 1 arguments>
```

An `LD_PRELOAD` shim (`src/tools/madvise_shim.c`) that leaves llama.cpp on
plain mmap and only adds hints to the model mapping: `MADV_SEQUENTIAL` and
`MADV_WILLNEED`, both on the whole mapping, once, right after llama.cpp maps
it. The defaults are the `madvise` config. Nothing else needs setting.

| Variable | Default | Meaning |
|---|---|---|
| `MA_MODEL` | unset | the GGUF file. Unset = the shim does nothing (plain mmap) |
| `MA_SEQUENTIAL` | `1` | `0` = no `MADV_SEQUENTIAL` |
| `MA_WILLNEED` | `file` | `file` (whole file once), `layer` (next layer as the model advances) or `off` |
| `MA_DEPTH` | `1` | layers ahead to `WILLNEED` in `layer` mode |

`layer` mode was measured and rejected: it was never faster and was slower at
25% (`docs/design.md`, "Baseline 2"). It stays for reruns of that comparison.

It prints a stats line on stderr at the end:
`madvise_shim: seq=1 willneed=file depth=1 trips=0 unit_entries=0 willneed_calls=1 willneed=2007.4 MiB failed=0`.
`failed` should be 0. In `layer` mode `unit_entries` should be about 37 per
forward pass (36 layers + output).

## libtoken_timer.so (per-token latency)

```bash
make                                         # builds build/libtoken_timer.so
env LD_PRELOAD="$PWD/build/libtoken_timer.so" TT_CSV=results/raw/run.tokens.csv \
  third_party/llama.cpp/build/bin/llama-completion <baseline 1 arguments>
scripts/analysis/token_stats.py results/raw/run.tokens.csv
```

An `LD_PRELOAD` shim (`src/tools/token_timer.c`) that times every call to
`llama_process()`, the one function in this llama.cpp version that runs a
forward pass. It doesn't change llama.cpp or its output. Each generated token
is one pass with one token in it, so each `gen` row is one token's latency,
page faults included. Put it after the other shim with any config:
`LD_PRELOAD="$PWD/build/libmadvise_shim.so $PWD/build/libtoken_timer.so"` or
`LD_PRELOAD="$PWD/build/liblayerpager.so $PWD/build/libtoken_timer.so"`.
Unset `TT_CSV` = it does nothing.

The CSV, written when llama.cpp exits (nothing is written while it runs):

| Column | Meaning |
|---|---|
| `pass` | 0, 1, 2, ... |
| `kind` | `warmup` (before llama.cpp resets its timers), `prompt` (more than one token), `gen` (one token) |
| `n_tokens` | tokens in the batch |
| `start_ms` | when the pass started, ms after the first pass |
| `latency_ms` | how long the pass took (`CLOCK_MONOTONIC` around `llama_process()`) |
| `gap_ms` | time since the previous pass ended: sampling and printing |

With the baseline 1 command there are 33 passes: 1 warmup, 1 prompt (7
tokens) and 31 gen. The 32nd token comes out of the prompt pass. The `gen`
latencies add up to llama.cpp's own `eval time` line to within 0.01%.

`scripts/analysis/token_stats.py FILE_OR_DIR ...` prints one row per run (a
directory is searched for `*tokens.csv`), plus an `ALL` row that pools every
token when given several runs of one config. `--csv` writes CSV.

| Column | Meaning |
|---|---|
| `mean_ms`, `p50_ms`, `max_ms` | over the run's `gen` passes |
| `p99_ms` | nearest rank (the `ceil(0.99 n)`-th smallest). With 31 tokens that's the slowest one, so for a real p99 use the `ALL` row over a cell's 10 runs (310 tokens) |
| `tok_s` | `n_gen / sum(latency)`: the same number as llama.cpp's `tokens per second` |
| `e2e_tok_s` | also counts the gaps between passes |
| `prompt_ms` | the prompt pass |

## verify_limit.sh

Run once on each new VM (takes about 10 s):

```
1. anon under cap (100 MB in 200M)    -> runs, no OOM
2. anon over cap (400 MB in 200M)     -> OOM-killed: swap is off
3. file read over cap (2 GB in 200M)  -> finishes, cache reclaimed, no OOM
4. percent limit                      -> 50% == half the model size
```

Every test also checks that `memory.peak` stayed at or under the cap.
It should end with `ALL PASS: memory cap is enforced`.

## io_bandwidth.sh

Run it on an idle VM (not while llama.cpp is building or a benchmark is running):

```bash
scripts/bench/io_bandwidth.sh          # 3 runs per setting, about 1 minute
scripts/bench/io_bandwidth.sh -r 5     # more runs
```

It reads the model file with fio in two ways:
- **O_DIRECT, `pread`:** chunk sizes 256K, 1M and 4M with 1, 2 and 4 threads.
  This is how LayerPager's loader threads read, so it is the speed the pager
  can reach. With N threads, each thread reads its own 1/N of the file.
- **Buffered, 1M, 1 thread, after `drop_caches.sh`:** roughly what kernel
  readahead gives the mmap baselines.

It prints the median bandwidth of each setting (in MB/s, 10^6 bytes per
second) and the individual runs. The file is opened read-only.

## compute_time.sh

```bash
scripts/bench/compute_time.sh          # warm-up + 5 runs, about 1 minute
scripts/bench/compute_time.sh -r 10
```

Runs the baseline 1 `llama-completion` command with no cap: once to warm the
page cache, then the given number of times. It prints each run's generation
ms/token and the median. With the whole model cached there is no paging, so
no config can generate tokens faster than this. Results are in
`docs/experiment-plan.md` under "Best-case bound".
