# Final report

`report.pdf` is the submitted final report (7 pages).

## Figures and tables

| Item | Content | Produced by |
|---|---|---|
| Figure 1 | LayerPager's structure | `figure1_design.tex` (TikZ): `make design-figure` writes `figure1_design.pdf` |
| Figure 2 | mean latency per token vs. cap | `scripts/analysis/summarize.py --paper` → `figures/latency.pdf` |
| Figure 3 | data read per run vs. cap | `scripts/analysis/summarize.py --paper` → `figures/bytes_read.pdf` |
| Table 1 | main matrix | `scripts/analysis/summarize.py` → `results/summary.csv` |
| Table 2 | success criteria at 50% | `scripts/analysis/check_success.py` → `results/success_check.txt` |
| Table 3 | 4 vs. 3 llama.cpp threads | `scripts/bench/threads_ab.sh` → `results/threads_ab_50.csv` |
| Table 4 | two models, one cap | `scripts/analysis/summarize_shared.py` → `results/shared_summary.csv` |

`make figures` regenerates every plot and table file from the committed
results. `figures/` also holds four plots that aren't in the report
(`faults`, `p99`, `peak_memory`, `shared_latency`), since the same scripts draw them.
The report text uses some of their numbers: LayerPager takes 32-140x fewer
faults than mmap, and peaks 50-99 MiB under the cap.

## Where the other numbers come from

Every number in the report is in `results/` or `docs/experiment-plan.md`:

- **The first mmap experiment** (8.1 → 0.6 tokens/s, 61 GiB read):
  `docs/experiment-plan.md`, "First-week check".
- **The best-case bound** (124 / 152 ms):
  `results/compute_time_matrix.txt` and the `bound` rows of `results/summary.csv`.
- **The per-chunk read and copy times** (0.67 / 1.95 ms): `docs/design.md`.
- **The 78-run tuning sweep:** `results/tune_pager.csv` (60 runs) and
  `results/tune_pager_confirm.csv` (18), from `scripts/bench/tune_pager.sh`.
- **`UFFDIO_COPY` at 2.55 µs per page:** the bpftrace fault trace,
  `results/fault_trace_*.txt` (`scripts/analysis/trace_faults.sh`).
