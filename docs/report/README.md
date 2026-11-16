# Final report (#27)

`report.tex` (IEEEtran, two columns) with `refs.bib`. `report.pdf` is the
built copy.

## Build

```bash
sudo apt-get install -y --no-install-recommends texlive-latex-recommended \
  texlive-latex-extra texlive-fonts-recommended texlive-publishers latexmk
cd docs/report && latexmk -pdf report.tex      # latexmk -c cleans up
```

On Overleaf: upload `report.tex`, `refs.bib` and the `figures/` folder.

## Figures

`figures/*.pdf` are the analysis plots drawn at column width without titles
(the captions carry them). To regenerate them from the committed results:

```bash
scripts/analysis/summarize.py --paper --formats pdf --plots docs/report/figures
scripts/analysis/summarize_shared.py --paper --formats pdf --plots docs/report/figures
```

Both commands also rewrite `results/summary.csv` / `results/shared_summary.csv`,
which come out the same. Figure 1 (the design) is TikZ inside `report.tex`.

## Where the numbers come from

Every number in the report is in `docs/experiment-plan.md`, `docs/design.md` or
`results/`: the matrix (#23) in `results/summary.csv`, the success check (#25)
in `results/success_check.txt`, the thread A/B in `results/threads_ab_50.csv`,
the fault trace (#22) in `results/fault_trace_*.txt`, and the two-model runs
(#26) in `results/shared_summary.csv`.
