#!/usr/bin/env python3
"""Summarize the two-models-one-budget runs (#26).

Usage: scripts/analysis/summarize_shared.py [--collect DIR] [--runs CSV] [--tokens CSV]
                                            [--out CSV] [--plots DIR] [--formats png,svg]

--collect DIR first reads run_shared.sh's runs (DIR/<config>/<limit>/<run>/,
e.g. results/raw/shared) and writes --runs (one row per run; every
metrics.txt key, plus user_s/sys_s/cpu_pct from log.txt and `valid`) and
--tokens (every forward pass of both processes, with a `proc` column, a or b).
Without it, the script summarizes the CSVs already there.

--out (results/shared_summary.csv) has one row per (config, limit_pct, metric):
n, median, q1, q3, min, max, over valid runs. limit_pct is a percent of BOTH
model files together. Metrics:
  proc_tok_s, proc_mean_ms  each process's own tok/s and mean ms/token
                            (two values per run)
  slower_tok_s              the slower process's tok/s, per run
  total_tok_s               both processes' tok/s added: throughput of the pair
  imbalance                 faster / slower process's tok/s, per run (1 = even)
  proc_lp_stall_ms          LayerPager's fault waits, per process
  peak_mib, read_mib, wall_s, user_s, sys_s, cpu_pct
                            the cgroup's, for both processes together
  p99_pooled_ms             p99 over every generated token of both processes in
                            all the cell's runs (nearest rank); value in
                            `median`, n = tokens

Plot in --plots: shared_latency (not in the report), each process's mean
ms/token vs. cap. --paper draws it at column width without a title, as in
summarize.py. The printed table holds the numbers in the report's Table 4.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_runs import read_log, read_metrics  # noqa: E402
from summarize import (AXIS, COLOR, CONFIGS, DODGE, GRID, INK, INK2, MUTED, NAMES,  # noqa: E402
                       SURFACE, fmt, spread)
from token_stats import pct  # noqa: E402

# Columns that go first in shared_runs.csv; the rest follow alphabetically.
# "a_"/"b_" prefixes are the two llama.cpp processes.
FIRST = ["config", "limit_pct", "run", "valid", "a_tok_s", "b_tok_s", "a_mean_ms", "b_mean_ms",
         "peak_mib", "limit_bytes", "read_mib", "oom_kill", "exit_code", "identical",
         "a_identical", "b_identical"]
# Metrics measured for the whole cgroup (both processes together), not per process.
GROUP = ["peak_mib", "read_mib", "wall_s", "user_s", "sys_s", "cpu_pct"]
MIB = 1048576


def collect(root, runs_path, tokens_path):
    """Turn run_shared.sh's per-run folders into shared_runs.csv (one row per
    run) and shared_tokens.csv (one row per forward pass of each process)."""
    rows, unfinished = [], 0
    for d, _, files in os.walk(root):
        if "metrics.txt" not in files:
            continue
        if "done" not in files:
            unfinished += 1
            continue
        m = read_metrics(os.path.join(d, "metrics.txt"))
        for k, v in read_log(os.path.join(d, "log.txt")).items():
            m.setdefault(k, v)
        m["valid"] = "yes" if (m.get("exit_code") == "0" and m.get("oom_kill") == "0"
                               and m.get("identical") == "yes") else "no"
        m["_dir"] = d
        rows.append(m)
    if not rows:
        sys.exit(f"no finished runs under {root}")
    order = {c: i for i, c in enumerate(CONFIGS)}
    rows.sort(key=lambda m: (order.get(m["config"], 9), int(m["limit_pct"]), int(m["run"])))
    keys = FIRST + sorted({k for m in rows for k in m} - set(FIRST) - {"_dir"})
    with open(runs_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n = 0
    with open(tokens_path, "w", newline="") as out:
        w = None
        for m in rows:
            for p in ("a", "b"):
                path = os.path.join(m["_dir"], p, "tokens.csv")
                if not os.path.exists(path):
                    continue
                with open(path, newline="") as t:
                    for r in csv.DictReader(t):
                        if w is None:
                            w = csv.writer(out)
                            cols = list(r)
                            w.writerow(["config", "limit_pct", "run", "proc"] + cols)
                        w.writerow([m["config"], m["limit_pct"], m["run"], p] + [r[c] for c in cols])
                        n += 1
    bad = sum(m["valid"] != "yes" for m in rows)
    print(f"wrote {runs_path} ({len(rows)} runs, {bad} not valid, {unfinished} unfinished skipped)"
          f" and {tokens_path} ({n} passes)", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Summarize the two-models-one-budget runs.")
    ap.add_argument("--collect", metavar="DIR", help="read run_shared.sh's runs from DIR first")
    ap.add_argument("--runs", default="results/shared_runs.csv")
    ap.add_argument("--tokens", default="results/shared_tokens.csv")
    ap.add_argument("--out", default="results/shared_summary.csv")
    ap.add_argument("--plots", default="results/plots", help="'' to skip the plots")
    ap.add_argument("--formats", default="png")
    ap.add_argument("--paper", action="store_true", help="column-width figure without a title, for the report")
    a = ap.parse_args()
    if a.collect:
        collect(a.collect, a.runs, a.tokens)

    with open(a.runs, newline="") as f:
        runs = [r for r in csv.DictReader(f)]
    valid = [r for r in runs if r["valid"] == "yes"]
    if len(valid) < len(runs):
        print(f"note: {len(runs) - len(valid)} invalid runs left out", file=sys.stderr)
    cells = {}
    for r in valid:
        cells.setdefault((r["config"], int(r["limit_pct"])), []).append(r)
    limits = sorted({l for _, l in cells})
    cap_mib = {int(r["limit_pct"]): int(r["limit_bytes"]) / MIB for r in valid}

    # Per-cell metrics. f(k): one value per run; both(k): two per run (a and b).
    summary = {}
    for (c, l), rs in cells.items():
        f = lambda k: [float(r[k]) for r in rs if r.get(k)]
        both = lambda k: [float(r[p + k]) for r in rs for p in ("a_", "b_") if r.get(p + k)]
        tok = [(float(r["a_tok_s"]), float(r["b_tok_s"])) for r in rs]
        metrics = {
            "proc_tok_s": both("tok_s"),
            "proc_mean_ms": both("mean_ms"),
            "slower_tok_s": [min(t) for t in tok],
            "total_tok_s": [sum(t) for t in tok],
            "imbalance": [max(t) / min(t) for t in tok],
            "proc_lp_stall_ms": both("lp_stall_ms"),
        }
        metrics.update({k: f(k) for k in GROUP})
        for k, v in metrics.items():
            if v:
                summary[(c, l, k)] = spread(v)

    # Pooled p99 over every generated token of both processes in the cell.
    if os.path.exists(a.tokens):
        keep = {(r["config"], r["limit_pct"], r["run"]) for r in valid}
        gen = {}
        with open(a.tokens, newline="") as f:
            for t in csv.DictReader(f):
                if (t["config"], t["limit_pct"], t["run"]) in keep and t["kind"] == "gen":
                    gen.setdefault((t["config"], int(t["limit_pct"])), []).append(float(t["latency_ms"]))
        for (c, l), lat in gen.items():
            summary[(c, l, "p99_pooled_ms")] = {"n": len(lat), "median": pct(sorted(lat), 99)}

    # Write shared_summary.csv, then print the table.
    order = {c: i for i, c in enumerate(CONFIGS)}
    mnames = ["proc_tok_s", "proc_mean_ms", "slower_tok_s", "total_tok_s", "imbalance",
              "p99_pooled_ms", "proc_lp_stall_ms"] + GROUP
    morder = {m: i for i, m in enumerate(mnames)}
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        cols = ["n", "median", "q1", "q3", "min", "max"]
        w.writerow(["config", "limit_pct", "metric"] + cols)
        for k in sorted(summary, key=lambda k: (order.get(k[0], 9), k[1], morder.get(k[2], 99))):
            w.writerow(list(k) + [fmt(summary[k].get(c)) for c in cols])
    print(f"wrote {a.out}", file=sys.stderr)

    g = lambda c, l, m: summary.get((c, l, m), {}).get("median", float("nan"))
    print(f"{'cap':>4} {'config':<11} {'n':>2} {'tok/s each':>10} {'slower':>7} {'total':>6} {'faster/slower':>13}"
          f" {'mean ms':>8} {'p99 ms':>7} {'GiB read':>9} {'peak MiB':>9}")
    for l in limits:
        for c in CONFIGS:
            if (c, l, "proc_tok_s") not in summary:
                continue
            print(f"{l:>3}% {c:<11} {len(cells[(c, l)]):>2} {g(c, l, 'proc_tok_s'):10.2f} {g(c, l, 'slower_tok_s'):7.2f}"
                  f" {g(c, l, 'total_tok_s'):6.2f} {g(c, l, 'imbalance'):13.2f} {g(c, l, 'proc_mean_ms'):8.0f}"
                  f" {g(c, l, 'p99_pooled_ms'):7.0f} {g(c, l, 'read_mib') / 1024:9.1f} {g(c, l, 'peak_mib'):9.0f}")

    if a.plots:
        plot(a, summary, limits, cap_mib, cells)


def plot(a, summary, limits, cap_mib, cells):
    """Draw shared_latency, in the same style as summarize.py's figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    os.makedirs(a.plots, exist_ok=True)
    formats = [f.strip() for f in a.formats.split(",") if f.strip()]
    paper = a.paper
    fs = 7 if paper else 8.5
    plt.rcParams.update({
        "font.size": 7 if paper else 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })
    n_runs = max(len(v) for v in cells.values())
    ticks = [f"{l}%\n{int(cap_mib[l]):,} MiB" for l in limits]

    def figure(title, subtitle, ylabel):
        if paper:   # the caption carries the title and subtitle
            fig = plt.figure(figsize=(3.4, 2.5), dpi=300)
            ax = fig.add_axes([0.18, 0.2, 0.56, 0.6])
            legend_y = 0.995
        else:
            lines = subtitle.count("\n")
            fig = plt.figure(figsize=(6.4, 4.4), dpi=200)
            ax = fig.add_axes([0.12, 0.15, 0.64, 0.62 - 0.04 * lines])
            fig.text(0.02, 0.955, title, fontsize=12, color=INK, weight="bold", va="top")
            fig.text(0.02, 0.895, subtitle, fontsize=8.5, color=INK2, va="top", linespacing=1.35)
            legend_y = 0.855 - 0.045 * lines
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("cap for both processes (share of both models)" if paper else
                      "memory cap for both processes together (share of the two model files)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(limits)
        ax.set_xticklabels(ticks)
        ax.set_xlim(limits[0] - 8, limits[-1] + 8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        return fig, ax, legend_y

    def lines(ax, metric, labels, handles):
        """One line per config (median, IQR whiskers); returns the highest q3, for the y limit."""
        top = 0
        for c in CONFIGS:
            pts = [(l, summary[(c, l, metric)]) for l in limits if (c, l, metric) in summary]
            if not pts:
                continue
            xs = [l + DODGE[c] for l, _ in pts]
            med = [s["median"] for _, s in pts]
            err = [[s["median"] - s["q1"] for _, s in pts], [s["q3"] - s["median"] for _, s in pts]]
            ax.errorbar(xs, med, yerr=err, color=COLOR[c], linewidth=2, elinewidth=1.4, capsize=0, marker="o",
                        markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
            labels.append((med[-1], NAMES[c]))
            handles.append(Line2D([], [], color=COLOR[c], linewidth=2, marker="o", markersize=6.5,
                                  markeredgecolor=SURFACE, markeredgewidth=1.2, label=NAMES[c]))
            top = max(top, max(s["q3"] for _, s in pts))
        return top

    def finish(fig, ax, legend_y, labels, handles, name):
        """Name each line at its right end (nudged apart so none overlap), add
        the legend, and save one file per format."""
        fig.canvas.draw()
        x_px = ax.transData.transform((limits[-1] + (4 if paper else 2.5), 0))[0]
        pts = sorted((ax.transData.transform((limits[-1], y))[1], t) for y, t in labels)
        gap, placed = (fs + 2.5) * fig.dpi / 72, []
        for y, t in pts:
            if placed and y - placed[-1][0] < gap:
                y = placed[-1][0] + gap
            placed.append((y, t))
        inv = ax.transData.inverted()
        for y, t in placed:
            xd, yd = inv.transform((x_px, y))
            ax.text(xd, yd, t, color=INK2, fontsize=fs, va="center", ha="left", clip_on=False)
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, legend_y),
                   ncol=2 if paper else len(handles), frameon=False, fontsize=fs, handlelength=1.8, columnspacing=1.2, labelcolor=INK2)
        for f in formats:
            path = os.path.join(a.plots, f"{name}.{f}")
            fig.savefig(path)
            print(f"wrote {path}", file=sys.stderr)
        plt.close(fig)

    fig, ax, ly = figure("Two models, one memory cap: per-token latency",
                         f"Each process's mean ms/token; two processes x {n_runs} cold-cache runs per point,\n"
                         "whiskers show the interquartile range. Both run -t 2 on 4 vCPUs.",
                         "mean latency per token (ms)")
    labels, handles = [], []
    top = lines(ax, "proc_mean_ms", labels, handles)
    ax.set_ylim(0, top * 1.08)
    finish(fig, ax, ly, labels, handles, "shared_latency")


if __name__ == "__main__":
    main()
