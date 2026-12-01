#!/usr/bin/env python3
"""Summarize the experiment matrix (#24): medians, spread, the best-case bound
and plots.

Usage: scripts/analysis/summarize.py [--runs CSV] [--tokens CSV] [--out CSV]
                                     [--plots DIR] [--formats png,svg]
                                     [--compute-ms MS] [--bw-mbs MBS]

Reads collect_runs.py's output (#23): results/runs.csv (one row per run) and
results/tokens_matrix.csv (every forward pass). Only valid runs count (exit 0,
no OOM kill, reference output).

results/summary.csv has one row per (config, limit_pct, metric):
  config, limit_pct, metric, n, median, q1, q3, min, max
- Per-run metrics (tok_s, mean_ms, p99_ms, major_faults, lp_faults, read_mib,
  peak_mib, ...): n is the number of runs, q1/q3 are quartiles
  (statistics.quantiles, method="inclusive").
- p99_pooled_ms: the p99 of every generated token of the cell's runs, by
  token_stats.py's nearest rank. One run has only 31 tokens, so its own p99
  is just its slowest token; pooling gives a real p99
  (docs/experiment-plan.md). n is the number of tokens, and the value is in
  `median` with no spread.
- config "bound": the best-case bound per cap (docs/experiment-plan.md, #12),
  for an ideal pager that keeps (cap - 100 MiB) of weights resident and reads
  the rest every token:
    compute_ms  ms/token with no cap and a warm cache (--compute-ms; default:
                the median of every run in results/compute_time_matrix.txt)
    io_ms       weights not kept / read bandwidth (--bw-mbs, default 9893 MB/s:
                O_DIRECT 1M x 4 threads, #12)
    mean_ms     max(compute_ms, io_ms), the bound
    tok_s       1000 / mean_ms
  Weights per token: the 36 layers plus output and output_norm, from
  results/layer_map_qwen2.5-3b.csv.

Plots (results/plots/, one file per format), with their figure in the report:
  latency      Figure 2  mean ms/token vs. cap, with the bound line
  bytes_read   Figure 3  GiB read per run, with the whole-model-every-pass line
  faults       (extra)   major faults for mmap/madvise; LayerPager's own
                         userfaultfd faults (major_faults doesn't count them,
                         #10). Log scale.
  peak_memory  (extra)   cgroup peak vs. cap, with the cap line
  p99          (extra)   pooled p99 ms/token vs. cap
Each point is the median of the cell's runs; whiskers are the IQR.
--paper draws them for a two-column paper instead (#27): 3.4 x 2.5 in, no
title or subtitle (the caption says it), smaller type. For the report:
  scripts/analysis/summarize.py --paper --formats pdf --plots docs/report/figures
"""
import argparse
import csv
import math
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from token_stats import pct  # noqa: E402  (same nearest-rank p99 as each run's)

CONFIGS = ["mmap", "madvise", "layerpager"]
NAMES = {"mmap": "mmap", "madvise": "mmap + madvise", "layerpager": "LayerPager"}
# Per-run metrics summarized, in this order (others in runs.csv are constants
# or identifiers: limit_bytes, exit_code, started, ...).
METRICS = ["tok_s", "e2e_tok_s", "mean_ms", "p50_ms", "p99_ms", "max_ms", "prompt_ms",
           "wall_s", "user_s", "sys_s", "cpu_pct", "major_faults", "minor_faults",
           "lp_faults", "lp_stall_ms", "lp_read_mib", "read_mib", "peak_mib"]
MIB = 1048576
NON_WEIGHT_MIB = 100.0   # KV cache, compute buffers, the binary (#4, #12)
DEFAULT_BW_MBS = 9893.0  # O_DIRECT 1M x 4 threads, median of 10 runs (#12)

# Chart colors: one per config, the same in every figure (blue, orange, green
# stay distinguishable from each other, including for common color-vision
# deficiencies). summarize_shared.py imports these so its figure matches.
COLOR = {"layerpager": "#2a78d6", "mmap": "#eb6834", "madvise": "#1baf7a"}
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"   # background, text, labels, ticks
GRID, AXIS = "#e1e0d9", "#c3c2b7"
DODGE = {"mmap": -1.0, "madvise": 0.0, "layerpager": 1.0}  # x offset, so equal values don't hide


def fmt(v):
    """A number for the CSV: integers without '.0', others to 3 decimals, NaN/None blank."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.3f}".rstrip("0").rstrip(".")


def spread(vals):
    """n, median, quartiles, min and max of a list of numbers."""
    s = sorted(vals)
    if len(s) >= 2:
        q1, _, q3 = st.quantiles(s, n=4, method="inclusive")
    else:
        q1 = q3 = s[0]
    return {"n": len(s), "median": st.median(s), "q1": q1, "q3": q3, "min": s[0], "max": s[-1]}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def default_compute_ms(path):
    """Median of every 'run N: generation X ms/token' line in compute_time.sh output."""
    with open(path) as f:
        xs = [float(m) for m in re.findall(r"^run \d+: generation\s+([\d.]+) ms/token", f.read(), re.M)]
    if not xs:
        sys.exit(f"no 'run N: generation ... ms/token' lines in {path}")
    return st.median(xs), len(xs)


def weights_per_token(layer_map):
    """Bytes every token reads: all blk extents plus output and output_norm."""
    rows = read_csv(layer_map)
    w = sum(int(r["bytes"]) for r in rows if r["unit"] in ("blk", "output", "output_norm"))
    size = max(int(r["end"]) for r in rows)
    return w, size


def main():
    ap = argparse.ArgumentParser(description="Summarize the experiment matrix (#24).")
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--tokens", default="results/tokens_matrix.csv",
                    help="per-pass rows (collect_runs.py --tokens); '' to skip p99_pooled_ms")
    ap.add_argument("--out", default="results/summary.csv")
    ap.add_argument("--plots", default="results/plots", help="'' to skip the plots")
    ap.add_argument("--formats", default="png", help="comma-separated: png, svg, pdf")
    ap.add_argument("--paper", action="store_true", help="column-width figures without titles, for the report")
    ap.add_argument("--layer-map", default="results/layer_map_qwen2.5-3b.csv")
    ap.add_argument("--compute-file", default="results/compute_time_matrix.txt")
    ap.add_argument("--compute-ms", type=float, help="override the compute time per token")
    ap.add_argument("--bw-mbs", type=float, default=DEFAULT_BW_MBS, help="read bandwidth, MB/s (10^6)")
    a = ap.parse_args()

    # Group the valid runs into cells, one per (config, cap).
    runs = read_csv(a.runs)
    valid = [r for r in runs if r.get("valid") == "yes"]
    if len(valid) < len(runs):
        print(f"note: {len(runs) - len(valid)} invalid runs left out", file=sys.stderr)
    if not valid:
        sys.exit(f"no valid runs in {a.runs}")
    limits = sorted({int(r["limit_pct"]) for r in valid})
    cells = {}
    for r in valid:
        cells.setdefault((r["config"], int(r["limit_pct"])), []).append(r)
    cap_mib = {int(r["limit_pct"]): int(r["limit_bytes"]) / MIB for r in valid}

    # Per-run metrics
    summary = {}   # (config, limit, metric) -> spread dict
    for (c, l), rs in cells.items():
        for m in METRICS:
            vals = [float(r[m]) for r in rs if r.get(m, "") != ""]
            if vals:
                summary[(c, l, m)] = spread(vals)

    # Pooled p99 (over all generated tokens of a cell's runs) and the number of
    # forward passes per run (for the "whole model every pass" line).
    passes_per_run = None
    if a.tokens:
        toks = read_csv(a.tokens)
        keep = {(r["config"], r["limit_pct"], r["run"]) for r in valid}
        gen, npass = {}, {}
        for t in toks:
            k = (t["config"], t["limit_pct"], t["run"])
            if k not in keep:
                continue
            npass[k] = npass.get(k, 0) + 1
            if t["kind"] == "gen":
                gen.setdefault((t["config"], int(t["limit_pct"])), []).append(float(t["latency_ms"]))
        for (c, l), lat in gen.items():
            summary[(c, l, "p99_pooled_ms")] = {"n": len(lat), "median": pct(sorted(lat), 99)}
        passes_per_run = st.median(npass.values()) if npass else None

    # Best-case bound: an ideal pager keeps (cap - 100 MiB) of weights and reads
    # the rest each token at full disk bandwidth; a token can't be faster than
    # the slower of that read and the compute itself.
    if a.compute_ms is not None:
        compute_ms, compute_src = a.compute_ms, "--compute-ms"
    else:
        compute_ms, n = default_compute_ms(a.compute_file)
        compute_src = f"median of {n} runs in {a.compute_file}"
    w_bytes, model_bytes = weights_per_token(a.layer_map)
    bound = {}
    for l in limits:
        kept = max(0.0, cap_mib[l] - NON_WEIGHT_MIB) * MIB
        read = max(0.0, w_bytes - kept)
        io_ms = read / (a.bw_mbs * 1e6) * 1000
        b = max(compute_ms, io_ms)
        bound[l] = b
        for m, v in (("compute_ms", compute_ms), ("io_ms", io_ms), ("mean_ms", b), ("tok_s", 1000 / b)):
            summary[("bound", l, m)] = {"median": v}

    write_summary(a.out, summary)
    print(f"wrote {a.out}", file=sys.stderr)
    print(f"bound: compute {compute_ms:.1f} ms/token ({compute_src}), read {a.bw_mbs:.0f} MB/s, "
          f"weights {w_bytes / MIB:.1f} MiB/token", file=sys.stderr)
    print_table(summary, limits)

    if a.plots:
        plot_all(a, summary, limits, cap_mib, bound, model_bytes, passes_per_run)


def write_summary(path, summary):
    """Write results/summary.csv, rows ordered by config, cap, then metric."""
    order = {c: i for i, c in enumerate(CONFIGS + ["bound"])}
    morder = {m: i for i, m in enumerate(METRICS + ["p99_pooled_ms", "compute_ms", "io_ms"])}
    keys = sorted(summary, key=lambda k: (order.get(k[0], 99), k[1], morder.get(k[2], 99)))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        cols = ["n", "median", "q1", "q3", "min", "max"]
        w.writerow(["config", "limit_pct", "metric"] + cols)
        for k in keys:
            s = summary[k]
            w.writerow(list(k) + [fmt(s.get(c)) for c in cols])


def print_table(summary, limits):
    """Print the medians as a table (the numbers in the report's Table 1)."""
    g = lambda c, l, m: summary.get((c, l, m), {}).get("median", float("nan"))
    print(f"{'cap':>4} {'config':<11} {'tok/s':>6} {'mean ms':>8} {'p99 ms':>7} {'GiB read':>9} {'peak MiB':>9}")
    for l in limits:
        for c in CONFIGS:
            if (c, l, "mean_ms") not in summary:
                continue
            print(f"{l:>3}% {c:<11} {g(c, l, 'tok_s'):6.2f} {g(c, l, 'mean_ms'):8.0f} "
                  f"{g(c, l, 'p99_pooled_ms'):7.0f} {g(c, l, 'read_mib') / 1024:9.1f} {g(c, l, 'peak_mib'):9.0f}")
        print(f"{l:>3}% {'bound':<11} {g('bound', l, 'tok_s'):6.2f} {g('bound', l, 'mean_ms'):8.0f}")


# ---------------------------------------------------------------- plots

def plot_all(a, summary, limits, cap_mib, bound, model_bytes, passes):
    """Draw the five figures. The helpers below are shared by all of them:
    figure() makes the canvas, series()/draw() plot one line per config with
    IQR whiskers, reference() adds a dashed/dotted reference line,
    direct_labels() names each line at its right end, save() writes the files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    os.makedirs(a.plots, exist_ok=True)
    formats = [f.strip() for f in a.formats.split(",") if f.strip()]
    paper = a.paper
    fs = 7 if paper else 8.5          # labels, legend
    plt.rcParams.update({
        "font.size": 7 if paper else 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })
    n_runs = max((s.get("n", 0) for k, s in summary.items() if k[2] == "mean_ms" and k[0] != "bound"), default=0)
    sub = f"Median of {n_runs} cold-cache runs per point; whiskers show the interquartile range."
    # Caps rounded down, as in docs/experiment-plan.md (the limit is never exceeded).
    ticks = [f"{l}%\n{int(cap_mib[l]):,} MiB" for l in limits]
    xlabel = (f"memory cap (share of the {model_bytes / 2**30:.2f} GiB model)" if paper else
              f"memory cap (share of the {model_bytes / 2**30:.2f} GiB model file)")

    def series(metric, scale=1.0, alt=None, names=None):
        """[(config, label, xs, med, q1, q3)] for the configs that have the metric."""
        out = []
        for c in CONFIGS:
            m = (alt or {}).get(c, metric)
            pts = [(l, summary[(c, l, m)]) for l in limits if (c, l, m) in summary]
            if not pts:
                continue
            xs = [l + DODGE[c] for l, _ in pts]
            med = [s["median"] * scale for _, s in pts]
            q1 = [s.get("q1", s["median"]) * scale for _, s in pts]
            q3 = [s.get("q3", s["median"]) * scale for _, s in pts]
            out.append((c, (names or NAMES)[c], xs, med, q1, q3))
        return out

    def figure(title, subtitle):
        """A blank figure: column-sized for the paper, or with a title for results/plots/."""
        if paper:   # the caption carries the title and subtitle
            fig = plt.figure(figsize=(3.4, 2.5), dpi=300)
            ax = fig.add_axes([0.18, 0.2, 0.56, 0.6])
            fig._legend_y = 0.995
        else:
            lines = subtitle.count("\n")    # extra subtitle lines push the legend and plot down
            fig = plt.figure(figsize=(6.4, 4.4), dpi=200)
            ax = fig.add_axes([0.12, 0.15, 0.64, 0.62 - 0.04 * lines])
            fig.text(0.02, 0.955, title, fontsize=12, color=INK, weight="bold", va="top")
            fig.text(0.02, 0.895, subtitle, fontsize=8.5, color=INK2, va="top", linespacing=1.35)
            fig._legend_y = 0.855 - 0.045 * lines
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel(xlabel)
        return fig, ax

    def line_axes(ax, ylabel):
        """x axis = the caps (with their MiB), plus the y label."""
        ax.set_ylabel(ylabel)
        ax.set_xticks(limits)
        ax.set_xticklabels(ticks)
        ax.set_xlim(limits[0] - 8, limits[-1] + 8)

    def draw(ax, ser, labels, handles):
        """One line per config: medians as dots, the IQR as whiskers."""
        for c, name, xs, med, q1, q3 in ser:
            err = [[m - lo for m, lo in zip(med, q1)], [hi - m for m, hi in zip(med, q3)]]
            ax.errorbar(xs, med, yerr=err, color=COLOR[c], linewidth=2, elinewidth=1.4, capsize=0,
                        marker="o", markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
            labels.append((med[-1], name))
            handles.append(Line2D([], [], color=COLOR[c], linewidth=2, marker="o", markersize=6.5,
                                  markeredgecolor=SURFACE, markeredgewidth=1.2, label=name))

    def reference(ax, ys, text, labels, handles, style="--"):
        """A gray reference line (the bound, or the whole model per pass)."""
        ax.plot(limits, ys, linestyle=style, color=MUTED, linewidth=1.4, zorder=2)
        labels.append((ys[-1], text))
        handles.append(Line2D([], [], linestyle=style, color=MUTED, linewidth=1.4, label=text))

    def direct_labels(fig, ax, labels):
        """Names at the right end of each line, in ink, nudged apart so none overlap."""
        fig.canvas.draw()
        x_px = ax.transData.transform((limits[-1] + (4 if paper else 2.5), 0))[0]
        pts = sorted((ax.transData.transform((limits[-1], y))[1], t) for y, t in labels)
        gap = (fs + 2.5) * fig.dpi / 72
        placed = []
        for y, t in pts:
            if placed and y - placed[-1][0] < gap:
                y = placed[-1][0] + gap
            placed.append((y, t))
        top = ax.transAxes.transform((0, 1.0))[1]
        if placed and placed[-1][0] > top:
            shift = placed[-1][0] - top
            placed = [(y - shift, t) for y, t in placed]
        inv = ax.transData.inverted()
        for y, t in placed:
            xd, yd = inv.transform((x_px, y))
            ax.text(xd, yd, t, color=INK2, fontsize=fs, va="center", ha="left", clip_on=False)

    def save(fig, name, handles):
        """Add the legend and write <plots>/<name>.<format> for each format."""
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, fig._legend_y),
                   ncol=2 if paper else len(handles), frameon=False, fontsize=fs, handlelength=1.8,
                   columnspacing=1.2, labelcolor=INK2)
        for f in formats:
            path = os.path.join(a.plots, f"{name}.{f}")
            fig.savefig(path)
            print(f"wrote {path}", file=sys.stderr)
        plt.close(fig)

    # 1. Mean latency, with the bound (report Figure 2)
    fig, ax = figure("Mean per-token latency vs. memory cap", sub)
    line_axes(ax, "mean latency per token (ms)")
    labels, handles = [], []
    ser = series("mean_ms")
    draw(ax, ser, labels, handles)
    reference(ax, [bound[l] for l in limits], "best-case bound", labels, handles)
    ax.set_ylim(0, max(max(q3) for *_, q3 in ser) * 1.08)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if 50 in limits:   # the headline cap's values, nothing else
        i = limits.index(50)
        for c, _, xs, med, _, _ in ser:
            ax.annotate(f"{med[i]:,.0f}", (xs[i], med[i]), xytext=(-6, 7), textcoords="offset points",
                        ha="right", fontsize=fs - 0.5, color=INK)
        ax.annotate(f"{bound[50]:,.0f}", (50, bound[50]), xytext=(-6, 6), textcoords="offset points",
                    ha="right", fontsize=fs - 0.5, color=INK2)
    direct_labels(fig, ax, labels)
    save(fig, "latency", handles)

    # 2. Pooled p99 (not in the report)
    ser =series("p99_pooled_ms")
    if ser:
        n_tok = max(s["n"] for k, s in summary.items() if k[2] == "p99_pooled_ms")
        fig, ax = figure("p99 per-token latency vs. memory cap",
                         f"p99 of all {n_tok} generated tokens in each cell's {n_runs} runs (nearest rank).")
        line_axes(ax, "p99 latency per token (ms)")
        labels, handles = [], []
        draw(ax, ser, labels, handles)
        ax.set_ylim(0, max(max(m) for _, _, _, m, _, _ in ser) * 1.1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        direct_labels(fig, ax, labels)
        save(fig, "p99", handles)

    # 3. Faults (log): major faults, but LayerPager's own fault count (not in the report)
    ser =series("major_faults", alt={"layerpager": "lp_faults"},
                 names=dict(NAMES, layerpager="LayerPager (uffd)"))
    fig, ax = figure("Page faults per run vs. memory cap",
                     "Major faults for mmap and madvise. For LayerPager, its own userfaultfd (uffd) faults,\n"
                     "which major_faults doesn't count. Median of "
                     f"{n_runs} runs; whiskers show the IQR. Log scale.")
    line_axes(ax, "faults per run (log)" if paper else "faults per run (log scale)")
    ax.set_yscale("log")
    labels, handles = [], []
    draw(ax, ser, labels, handles)
    ax.set_ylim(min(min(q1) for *_, q1, _ in ser) / 2, max(max(q3) for *_, q3 in ser) * 2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    direct_labels(fig, ax, labels)
    save(fig, "faults", handles)

    # 4. Bytes read, with the whole model every pass (report Figure 3)
    subtitle = sub
    if passes:
        subtitle += f"\nDotted: the whole {model_bytes / 2**30:.2f} GiB model read on each of the {passes:.0f} passes."
    fig, ax = figure("Data read from storage per run vs. memory cap", subtitle)
    line_axes(ax, "GiB read per run")
    labels, handles = [], []
    ser = series("read_mib", scale=1 / 1024)
    draw(ax, ser, labels, handles)
    top = max(max(q3) for *_, q3 in ser)
    if passes:
        whole = model_bytes * passes / 2**30
        reference(ax, [whole] * len(limits), f"model x {passes:.0f} passes" if paper else "whole model per pass",
                  labels, handles, style=":")
        top = max(top, whole)
    ax.set_ylim(0, top * 1.1)
    direct_labels(fig, ax, labels)
    save(fig, "bytes_read", handles)

    # 5. Peak memory (not in the report): grouped bars (mmap and madvise fill
    # the cap exactly, so lines would hide each other), with the cap across each group.
    fig, ax = figure("Peak memory (cgroup) vs. memory cap",
                     f"Median of {n_runs} cold-cache runs; whiskers show the interquartile range.")
    ax.set_ylabel("peak memory (MiB)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    width, step = 0.24, 0.27
    handles = []
    for j, c in enumerate(CONFIGS):
        xs, med, lo, hi = [], [], [], []
        for i, l in enumerate(limits):
            s = summary.get((c, l, "peak_mib"))
            if not s:
                continue
            xs.append(i + (j - 1) * step)
            med.append(s["median"])
            lo.append(s["median"] - s["q1"])
            hi.append(s["q3"] - s["median"])
        if not xs:
            continue
        ax.bar(xs, med, width=width, color=COLOR[c], zorder=3)
        ax.errorbar(xs, med, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=0, zorder=4)
        handles.append(Patch(color=COLOR[c], label=NAMES[c]))
        if c == "layerpager" and not paper:   # the subject: how far under the cap it stays (too narrow in a column)
            for x, m, l in zip(xs, med, limits):
                ax.annotate(f"{m:,.0f}", (x, m), xytext=(0, -4), textcoords="offset points",
                            ha="center", va="top", fontsize=fs - 1, color="#ffffff", zorder=5)
    for i, l in enumerate(limits):
        ax.plot([i - 0.45, i + 0.45], [cap_mib[l]] * 2, linestyle="--", color=INK2, linewidth=1.2, zorder=5)
    ax.annotate("cap", (len(limits) - 1 + 0.45, cap_mib[limits[-1]]), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=fs, color=INK2)
    handles.append(Line2D([], [], linestyle="--", color=INK2, linewidth=1.2, label="cap"))
    ax.set_xticks(range(len(limits)))
    ax.set_xticklabels(ticks)
    ax.set_xlim(-0.6, len(limits) - 0.4)
    ax.set_ylim(0, max(cap_mib.values()) * 1.1)
    save(fig, "peak_memory", handles)


if __name__ == "__main__":
    main()
