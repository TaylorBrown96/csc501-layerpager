#!/usr/bin/env bash
# Measure how fast the model file can be read from disk: the I/O half of the
# best-case bound (#12).
#
# Usage: scripts/bench/io_bandwidth.sh [-m MODEL] [-r RUNS]
#
# Runs fio over the model file (read-only):
#   - O_DIRECT reads with pread, the way LayerPager's loader threads read:
#     chunk sizes 256K, 1M, 4M x 1, 2, 4 threads. With N threads, each thread
#     reads its own 1/N of the file.
#   - Buffered reads after dropping the page cache (1M, 1 thread): roughly
#     what kernel readahead gives the mmap baselines.
# Each setting runs RUNS times (default 3) and the table shows the median.
# Run it on an idle VM: a build or benchmark running at the same time skews it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
model="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"
runs=3

while getopts "m:r:" opt; do
  case "$opt" in
    m) model="$OPTARG" ;;
    r) runs="$OPTARG" ;;
    *) sed -n '5p' "$0" | sed 's/^# //' >&2; exit 1 ;;
  esac
done
command -v fio >/dev/null || { echo "fio missing: sudo apt install fio" >&2; exit 1; }
[[ -f "$model" ]] || { echo "model not found: $model (run scripts/env/get_model.sh)" >&2; exit 1; }
model="$(readlink -f "$model")"
size=$(stat -c %s "$model")
fstype=$(stat -f -c %T "$model")
if [[ "$fstype" == nfs* ]]; then
  echo "warning: $model is on NFS; numbers will not match the local disk" >&2
fi

chunk=$((4 * 1024 * 1024))          # every job's share is a multiple of the largest bs
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

# One fio run; prints the aggregate read bandwidth in bytes/s.
run_fio() {   # <direct 0|1> <bs> <threads>
  local direct=$1 bs=$2 jobs=$3
  local part=$(( size / jobs / chunk * chunk ))
  [[ "$direct" == 0 ]] && "$ROOT/scripts/bench/drop_caches.sh" >/dev/null
  fio --name=read --filename="$model" --readonly --rw=read --ioengine=psync \
      --direct="$direct" --bs="$bs" --numjobs="$jobs" --thread \
      --size="$part" --offset_increment="$part" --group_reporting \
      --output-format=json --output="$tmp/out.json" >/dev/null
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["jobs"][0]["read"]["bw_bytes"])' "$tmp/out.json"
}

echo "file:   $model ($size bytes, $fstype)"
dev="$(findmnt -no SOURCE --target "$model")"
echo "device: $dev, logical block $(lsblk -dno LOG-SEC "$dev" 2>/dev/null | tr -d ' ' || echo '?') bytes"
echo "kernel: $(uname -r), runs per setting: $runs"
echo
printf '%-9s %6s %8s %10s   %s\n' mode chunk threads "MB/s" "runs (MB/s)"

measure() {   # <label> <direct> <bs> <threads>
  local all=()
  for ((i = 0; i < runs; i++)); do all+=("$(run_fio "$2" "$3" "$4")"); done
  python3 - "$1" "$3" "$4" "${all[@]}" <<'EOF'
import statistics, sys
label, bs, jobs, vals = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) / 1e6 for v in sys.argv[4:]]
print(f"{label:<9} {bs:>6} {jobs:>8} {statistics.median(vals):>10.0f}   " + " ".join(f"{v:.0f}" for v in vals))
EOF
}

for bs in 256K 1M 4M; do
  for jobs in 1 2 4; do
    measure direct 1 "$bs" "$jobs"
  done
done
measure buffered 0 1M 1
