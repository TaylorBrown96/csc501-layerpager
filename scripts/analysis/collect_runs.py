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

A few columns come from the run's log.txt instead of metrics.txt (#25):
  user_s, sys_s, cpu_pct   CPU time of the whole run, from `time -v`
  lp_stall_ms, lp_passes   LayerPager's stats line: time llama.cpp's threads
                           waited in faults, and forward passes seen
"""
import argparse
import csv
import os
import re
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


LOG_FIELDS = [
    ("user_s", r"^\s*User time \(seconds\): ([\d.]+)"),
    ("sys_s", r"^\s*System time \(seconds\): ([\d.]+)"),
    ("cpu_pct", r"^\s*Percent of CPU this job got: (\d+)%"),
    ("lp_stall_ms", r"^layerpager: faults=.* stall=([\d.]+) ms"),
    ("lp_passes", r"^layerpager: faults=.* passes=(\d+)"),
]


def read_log(path):
    """The LOG_FIELDS found in a run's log.txt."""
    try:
        with open(path, errors="replace") as f:
            t = f.read()
    except OSError:
        return {}
    out = {}
    for k, rx in LOG_FIELDS:
        found = re.findall(rx, t, re.M)
        if found:
            out[k] = found[-1]
    return out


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
        for k, v in read_log(os.path.join(d, "log.txt")).items():
            m.setdefault(k, v)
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
