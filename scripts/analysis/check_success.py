#!/usr/bin/env python3
"""Check the project's success criteria (#25) on the experiment matrix.

Usage: scripts/analysis/check_success.py [--cap 50] [--runs CSV] [--summary CSV]
                                         [--threads CSV] > results/success_check.txt

At the given cap (default 50%, from docs/experiment-plan.md):
  1. LayerPager's mean latency is at least 1.5x better than plain mmap's
  2. LayerPager beats the madvise baseline
  3. LayerPager's peak memory stays under the limit
  4. how close LayerPager gets to the best-case bound, max(compute, I/O)
     per pass, and where the rest of its time goes

Inputs: results/runs.csv (collect_runs.py, #23), the bound rows of
results/summary.csv (summarize.py, #24) and, for item 4, the thread-count
A/B in results/threads_ab_<cap>.csv (scripts/bench/threads_ab.sh), if it
exists. Only valid runs count.

1 and 2 compare medians of the runs' mean ms/token. The 95% interval is a
percentile bootstrap of the ratio of medians (10,000 resamples, fixed seed),
so the output is the same every time. 3 uses the highest peak of any run, not
the median. Exits 1 if a criterion fails.
"""
import argparse
import csv
import os
import random
import re
import statistics as st
import sys

MIB = 1048576
BOOT, SEED = 10000, 501


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def boot_ratio(num, den, rng):
    """95% percentile-bootstrap interval of median(num) / median(den)."""
    rs = sorted(st.median(rng.choices(num, k=len(num))) / st.median(rng.choices(den, k=len(den)))
                for _ in range(BOOT))
    return rs[int(0.025 * BOOT)], rs[int(0.975 * BOOT) - 1]


def vcpus(env_path):
    try:
        m = re.search(r"(\d+) vCPU", open(env_path).read())
        return int(m.group(1)) if m else None
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description="Check the success criteria (#25).")
    ap.add_argument("--cap", type=int, default=50, help="percent of the model file (default 50)")
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--summary", default="results/summary.csv")
    ap.add_argument("--threads", help="threads_ab.sh output (default results/threads_ab_<cap>.csv)")
    ap.add_argument("--env", default="results/matrix_env.txt", help="for the vCPU count")
    ap.add_argument("--speedup", type=float, default=1.5, help="criterion 1's target (default 1.5)")
    a = ap.parse_args()
    threads_path = a.threads or f"results/threads_ab_{a.cap}.csv"

    runs = [r for r in read_csv(a.runs) if r["valid"] == "yes" and int(r["limit_pct"]) == a.cap]
    by = {c: [r for r in runs if r["config"] == c] for c in ("mmap", "madvise", "layerpager")}
    for c, rs in by.items():
        if not rs:
            sys.exit(f"no valid {c} runs at {a.cap}% in {a.runs}")
    lat = {c: [float(r["mean_ms"]) for r in rs] for c, rs in by.items()}
    med = {c: st.median(v) for c, v in lat.items()}
    rng = random.Random(SEED)
    out, ok = [], True
    p = out.append

    p(f"Success criteria at the {a.cap}% cap ({a.runs}: "
      + ", ".join(f"{len(rs)} valid {c} runs" for c, rs in by.items()) + ")")
    p("")

    # 1. >= 1.5x better than plain mmap on mean latency
    r1 = med["mmap"] / med["layerpager"]
    lo, hi = boot_ratio(lat["mmap"], lat["layerpager"], rng)
    worst = min(lat["mmap"]) / max(lat["layerpager"])
    pass1 = r1 >= a.speedup
    ok &= pass1
    p(f"1. LayerPager's mean latency at least {a.speedup}x better than plain mmap: {'PASS' if pass1 else 'FAIL'}")
    p(f"   mmap {med['mmap']:,.0f} ms / LayerPager {med['layerpager']:,.0f} ms per token = {r1:.2f}x"
      f" (95% CI {lo:.2f}-{hi:.2f}x)")
    p(f"   even LayerPager's slowest run against mmap's fastest: {worst:.2f}x")
    p("")

    # 2. beats madvise
    r2 = med["madvise"] / med["layerpager"]
    lo, hi = boot_ratio(lat["madvise"], lat["layerpager"], rng)
    pairs = [(m, l) for m in lat["madvise"] for l in lat["layerpager"]]
    wins = sum(l < m for m, l in pairs)
    pass2 = r2 > 1 and lo > 1
    ok &= pass2
    p(f"2. LayerPager beats the madvise baseline: {'PASS' if pass2 else 'FAIL'}")
    p(f"   madvise {med['madvise']:,.0f} ms / LayerPager {med['layerpager']:,.0f} ms per token = {r2:.2f}x"
      f" (95% CI {lo:.2f}-{hi:.2f}x)")
    p(f"   LayerPager was faster in {wins} of {len(pairs)} (madvise run, LayerPager run) pairs")
    p("")

    # 3. peak under the limit, in every run
    lp = by["layerpager"]
    limit = int(lp[0]["limit_bytes"])
    peak = max(int(r["peak_bytes"]) for r in lp)
    ooms = sum(r["oom_kill"] != "0" for r in lp)
    pass3 = peak < limit and ooms == 0 and all(r["within_limit"] == "yes" for r in lp)
    ok &= pass3
    p(f"3. LayerPager's peak memory under the limit: {'PASS' if pass3 else 'FAIL'}")
    p(f"   highest peak of {len(lp)} runs {peak / MIB:,.1f} MiB, limit {limit / MIB:,.1f} MiB"
      f" ({(limit - peak) / MIB:,.1f} MiB to spare); {ooms} OOM kills")
    p("")

    # 4. distance to the bound, and where the time goes
    bound = {r["metric"]: float(r["median"]) for r in read_csv(a.summary)
             if r["config"] == "bound" and int(r["limit_pct"]) == a.cap}
    b = bound["mean_ms"]
    kind = "compute-bound" if bound["compute_ms"] >= bound["io_ms"] else "I/O-bound"
    p("4. How close LayerPager gets to max(compute, I/O) per pass")
    p(f"   bound {b:,.0f} ms/token: compute {bound['compute_ms']:.1f} ms, I/O {bound['io_ms']:.1f} ms ({kind})")
    p(f"   LayerPager {med['layerpager']:,.0f} ms = {med['layerpager'] / b:.1f}x the bound"
      f" (madvise {med['madvise'] / b:.1f}x, mmap {med['mmap'] / b:.1f}x)")
    if lp[0].get("lp_stall_ms"):
        passes = st.median(float(r["lp_passes"]) for r in lp)
        stall = st.median(float(r["lp_stall_ms"]) for r in lp) / passes
        cpu_pass = st.median((float(r["user_s"]) + float(r["sys_s"])) / float(r["lp_passes"]) for r in lp)
        user, sys_ = (st.median(float(r[k]) for r in lp) for k in ("user_s", "sys_s"))
        cpu_pct = st.median(float(r["cpu_pct"]) for r in lp)
        n = vcpus(a.env)
        p(f"   waiting in faults: {stall:,.0f} ms per pass ({stall / med['layerpager']:.0%} of a token);"
          f" the other {med['layerpager'] - stall:,.0f} ms is CPU-side")
        p(f"   CPU per run: user {user:.1f} s + system {sys_:.1f} s = {cpu_pass:.2f} CPU-s per pass,"
          f" {cpu_pct:.0f}% CPU" + (f" of {n} vCPUs ({n * 100}%)" if n else ""))
    if os.path.exists(threads_path):
        ab = [r for r in read_csv(threads_path) if r["exit_code"] in ("0", "") and r["identical"] != "no"]
        def cell(config, t, k):
            v = [float(r[k]) for r in ab if r["config"] == config and r["threads"] == str(t) and r[k]]
            return (st.median(v), len(v)) if v else (None, 0)
        ts = sorted({int(r["threads"]) for r in ab}, reverse=True)
        p(f"   llama.cpp thread counts ({threads_path}, LayerPager at {a.cap}%, cold cache;"
          f" compute = no cap, warm cache):")
        for t in ts:
            lpm, n_lp = cell("layerpager", t, "ms_per_token")
            cm, _ = cell("compute", t, "ms_per_token")
            u, _ = cell("layerpager", t, "user_s")
            s_, _ = cell("layerpager", t, "sys_s")
            cu, _ = cell("compute", t, "user_s")
            if lpm is None:
                continue
            p(f"     -t {t}: LayerPager {lpm:,.0f} ms/token (user {u:.1f} s, system {s_:.1f} s; {n_lp} runs),"
              f" compute only {cm:,.0f} ms/token (user {cu:.1f} s)")
        if len(ts) >= 2:
            t_hi, t_lo = ts[0], ts[-1]
            fast = cell("layerpager", t_lo, "ms_per_token")[0]
            slow = cell("layerpager", t_hi, "ms_per_token")[0]
            if fast and slow:
                p(f"     LayerPager with -t {t_lo} instead of {t_hi}: {slow / fast:.2f}x faster, although compute"
                  f" alone is slower: the threads compete with the pager for the vCPUs")

    p("")
    p("All criteria pass." if ok else "Some criteria FAIL.")
    print("\n".join(out))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
