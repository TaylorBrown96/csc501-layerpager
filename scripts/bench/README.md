# Benchmark scripts

Owner: Ayden (with Taylor on experiment runs)

Planned:
- `drop_caches.sh`   cold-cache reset before every run
- `run_limited.sh`   cgroup v2 memory cap wrapper (systemd-run scope)
- `run_matrix.sh`    loops configs x limits x 10 runs, writes `results/raw/`
- configs: `mmap`, `madvise` (MADV_SEQUENTIAL + MADV_WILLNEED), `layerpager`
- limits: 25%, 50%, 75% of model file size
