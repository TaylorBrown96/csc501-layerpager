#!/usr/bin/env python3
"""Collect run_matrix.sh's runs into one CSV (#11).

Usage: scripts/analysis/collect_runs.py [DIR] > results/runs.csv

Reads every DIR/<config>/<limit>/<run>/metrics.txt (DIR defaults to
results/raw) whose run finished (a `done` file next to it) and writes one CSV
row per run, sorted by config, limit and run. The columns are every key in
metrics.txt, plus `valid`: yes when the run exited 0, had no OOM kill and
produced the reference output. Unfinished runs are counted on stderr and left
out.
"""
import csv
import os
import sys

FIRST = ["config", "limit_pct", "run", "valid", "tok_s", "mean_ms", "p50_ms", "p99_ms", "max_ms",
         "major_faults", "lp_faults", "read_bytes", "read_mib", "peak_bytes", "peak_mib", "limit_bytes",
         "within_limit", "oom_kill", "exit_code", "identical"]
ORDER = {"mmap": 0, "madvise": 1, "layerpager": 2}


def read_metrics(path):
    m = {}
    with open(path) as f:
        for line in f:
            k, sep, v = line.rstrip("\n").partition(": ")
            if sep:
                m[k] = v
    return m


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
    rows, unfinished = [], 0
    for d, _, files in os.walk(root):
        if "metrics.txt" not in files:
            continue
        if "done" not in files:
            unfinished += 1
            continue
        m = read_metrics(os.path.join(d, "metrics.txt"))
        m["valid"] = "yes" if (m.get("exit_code") == "0" and m.get("oom_kill") == "0"
                               and m.get("identical") == "yes") else "no"
        rows.append(m)
    if not rows:
        sys.exit(f"no finished runs under {root}")

    rows.sort(key=lambda m: (ORDER.get(m.get("config"), 9), int(m.get("limit_pct", 0)), int(m.get("run", 0))))
    keys = FIRST + sorted({k for m in rows for k in m} - set(FIRST))
    w = csv.DictWriter(sys.stdout, fieldnames=keys, restval="")
    w.writeheader()
    w.writerows(rows)
    bad = sum(m["valid"] != "yes" for m in rows)
    print(f"{len(rows)} runs ({bad} not valid), {unfinished} unfinished skipped", file=sys.stderr)


if __name__ == "__main__":
    main()
