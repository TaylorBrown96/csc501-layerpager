#!/usr/bin/env python3
"""Collect run_matrix.sh's runs into one CSV (#11).

Usage: scripts/analysis/collect_runs.py [--tokens FILE] [DIR] > results/runs.csv

Reads every DIR/<config>/<limit>/<run>/metrics.txt (DIR defaults to
results/raw) whose run finished (a `done` file next to it) and writes one CSV
row per run, sorted by config, limit and run. The columns are every key in
metrics.txt, plus `valid`: yes when the run exited 0, had no OOM kill and
produced the reference output. Unfinished runs are counted on stderr and left
out.

--tokens FILE also writes every finished run's tokens.csv (one row per forward
pass, #9) into FILE, with config, limit_pct and run in front, so the per-pass
latencies can be committed while results/raw stays out of git (#23).
"""
import argparse
import csv
import os
import sys

FIRST = ["config", "limit_pct", "run", "valid", "tok_s", "mean_ms", "p50_ms", "p99_ms", "max_ms",
         "major_faults", "lp_faults", "read_bytes", "read_mib", "peak_bytes", "peak_mib", "limit_bytes",
         "within_limit", "oom_kill", "exit_code", "identical"]
ORDER = {"mmap": 0, "madvise": 1, "layerpager": 2}


def read_metrics(path):
    m = {}
    # newline="\n" and dropping "\r": metrics.txt written before #23's fix to
    # token_stats.py has "prompt_ms\r: 123.456\r", which universal newlines
    # (the default, and newline="") split into two lines, losing the key.
    with open(path, newline="\n") as f:
        for line in f:
            k, sep, v = line.replace("\r", "").rstrip("\n").partition(": ")
            if sep:
                m[k] = v
    return m


def main():
    ap = argparse.ArgumentParser(description="Collect run_matrix.sh's runs into one CSV.")
    ap.add_argument("dir", nargs="?", default="results/raw")
    ap.add_argument("--tokens", metavar="FILE", help="also write all runs' per-pass rows here")
    a = ap.parse_args()
    root = a.dir
    rows, unfinished = [], 0
    for d, _, files in os.walk(root):
        if "metrics.txt" not in files:
            continue
        if "done" not in files:
            unfinished += 1
            continue
        m = read_metrics(os.path.join(d, "metrics.txt"))
        m["_dir"] = d
        m["valid"] = "yes" if (m.get("exit_code") == "0" and m.get("oom_kill") == "0"
                               and m.get("identical") == "yes") else "no"
        rows.append(m)
    if not rows:
        sys.exit(f"no finished runs under {root}")

    rows.sort(key=lambda m: (ORDER.get(m.get("config"), 9), int(m.get("limit_pct", 0)), int(m.get("run", 0))))
    keys = FIRST + sorted({k for m in rows for k in m} - set(FIRST))
    keys.remove("_dir")
    w = csv.DictWriter(sys.stdout, fieldnames=keys, restval="", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    if a.tokens:
        write_tokens(a.tokens, rows)
    bad = sum(m["valid"] != "yes" for m in rows)
    print(f"{len(rows)} runs ({bad} not valid), {unfinished} unfinished skipped", file=sys.stderr)


def write_tokens(path, rows):
    n = 0
    with open(path, "w", newline="") as out:
        w = None
        for m in rows:
            f = os.path.join(m["_dir"], "tokens.csv")
            if not os.path.exists(f):
                continue
            with open(f, newline="") as t:
                for r in csv.DictReader(t):
                    if w is None:
                        w = csv.writer(out)
                        cols = list(r)
                        w.writerow(["config", "limit_pct", "run"] + cols)
                    w.writerow([m["config"], m["limit_pct"], m["run"]] + [r[c] for c in cols])
                    n += 1
    print(f"wrote {path} ({n} passes)", file=sys.stderr)


if __name__ == "__main__":
    main()
