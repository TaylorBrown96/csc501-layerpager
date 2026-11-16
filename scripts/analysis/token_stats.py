#!/usr/bin/env python3
"""Per-run token latency stats from token_timer CSVs (#9).

Usage:
  scripts/analysis/token_stats.py FILE_OR_DIR [...]       # table
  scripts/analysis/token_stats.py --csv FILE_OR_DIR [...] # CSV on stdout

Each FILE is a CSV written by build/libtoken_timer.so (TT_CSV=...). A
directory is searched recursively for *tokens.csv. Each file is one run.
For each run it prints:

  n_gen        generated-token passes (llama.cpp's "eval ... runs")
  mean_ms      mean per-token latency (one llama_process() pass)
  p50_ms       median
  p99_ms       99th percentile, nearest-rank: the ceil(0.99 n)-th smallest.
               With 31 tokens per run this is the slowest token; pool runs
               (the "ALL" row) for a p99 that isn't just the max.
  max_ms       slowest token
  tok_s        n_gen / sum(latency): the same number as llama.cpp's
               "eval time ... tokens per second" line
  e2e_tok_s    n_gen / (sum(latency) + sum(gap)): includes sampling and
               printing between passes
  prompt_ms    time of the prompt pass(es)

With more than one run, an ALL row pools every generated token of every run
(mean, p50, p99, max over all tokens; tok_s over the total time).
"""
import argparse
import csv
import math
import os
import sys


def find_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in files if f.endswith("tokens.csv")]
        else:
            out.append(p)
    return sorted(out)


def pct(sorted_vals, q):
    """Nearest-rank percentile of an already sorted list."""
    if not sorted_vals:
        return float("nan")
    k = max(1, math.ceil(q / 100.0 * len(sorted_vals)))
    return sorted_vals[k - 1]


def summarize(name, lat, gap, prompt_ms):
    s = sorted(lat)
    total = sum(lat)
    return {
        "run": name,
        "n_gen": len(lat),
        "mean_ms": total / len(lat) if lat else float("nan"),
        "p50_ms": pct(s, 50),
        "p99_ms": pct(s, 99),
        "max_ms": s[-1] if s else float("nan"),
        "tok_s": len(lat) * 1e3 / total if total else float("nan"),
        "e2e_tok_s": len(lat) * 1e3 / (total + sum(gap)) if total else float("nan"),
        "prompt_ms": prompt_ms,
    }


def read_run(path):
    lat, gap, prompt_ms = [], [], 0.0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["kind"] == "gen":
                lat.append(float(row["latency_ms"]))
                gap.append(float(row["gap_ms"] or 0))
            elif row["kind"] == "prompt":
                prompt_ms += float(row["latency_ms"])
    return lat, gap, prompt_ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="token CSVs or directories holding *tokens.csv")
    ap.add_argument("--csv", action="store_true", help="write CSV instead of a table")
    args = ap.parse_args()

    files = find_files(args.paths)
    if not files:
        sys.exit("no token CSVs found")
    rows, all_lat, all_gap, all_prompt = [], [], [], 0.0
    for path in files:
        lat, gap, prompt_ms = read_run(path)
        if not lat:
            print(f"warning: no generated tokens in {path}", file=sys.stderr)
            continue
        rows.append(summarize(path, lat, gap, prompt_ms))
        all_lat += lat
        all_gap += gap
        all_prompt += prompt_ms
    if len(rows) > 1:
        rows.append(summarize("ALL", all_lat, all_gap, all_prompt / len(rows)))

    cols = ["run", "n_gen", "mean_ms", "p50_ms", "p99_ms", "max_ms", "tok_s", "e2e_tok_s", "prompt_ms"]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    if args.csv:
        # "\n", not csv's default "\r\n": run_matrix.sh pipes this through awk
        # into metrics.txt, and a stray "\r" there hid prompt_ms (#23).
        w = csv.writer(sys.stdout, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r[c]) for c in cols])
        return
    width = max(len(r["run"]) for r in rows)
    print(f"{'run':<{width}}  n_gen  mean_ms   p50_ms   p99_ms   max_ms  tok_s  e2e_tok_s  prompt_ms")
    for r in rows:
        print(f"{r['run']:<{width}}  {r['n_gen']:5d}  {r['mean_ms']:7.1f}  {r['p50_ms']:7.1f}  {r['p99_ms']:7.1f}"
              f"  {r['max_ms']:7.1f}  {r['tok_s']:5.2f}  {r['e2e_tok_s']:9.2f}  {r['prompt_ms']:9.1f}")


if __name__ == "__main__":
    main()
