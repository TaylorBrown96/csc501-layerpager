# Experiment plan

| Factor | Levels |
|--------|--------|
| Config | plain mmap, mmap + madvise, LayerPager |
| Memory limit | 25%, 50%, 75% of model size (plus unlimited as reference) |
| Runs | at least 10 per cell, cold cache each run |

Metrics per run: mean and p99 per-token latency, tokens/sec, major faults,
bytes read from storage, peak memory (cgroup memory.peak).

Report: median and spread (IQR or min/max) per cell.

Best-case bound per pass: max(compute time, I/O time), where
- compute time = per-token time with no memory limit and warm cache
- I/O time = bytes per pass / measured sequential O_DIRECT read bandwidth

Success: at 50% limit, LayerPager >= 1.5x faster than plain mmap (mean
latency), faster than madvise, and peak memory under the limit.
