#!/usr/bin/env bash
# Sweep LayerPager's settings under memory caps (#21).
#
# Usage: scripts/bench/tune_pager.sh [-r RUNS] [-o CSV] [-c]
#
# For each cap (25/50/75% of the model, LP_BUDGET = cap - 125 MiB) it runs
# baseline 1's llama-completion command on LayerPager, cold cache, through
# run_limited.sh:
#   - prefetch depth {1, 2} x chunk size {1M, 2M, 4M, 8M}, 2 prefetch threads
#   - prefetch threads {1, 3} at depth 2, chunk 4M
# RUNS times each (default 2). One CSV row per run is appended to the output
# (default results/tune_pager.csv) as soon as the run ends, so a partial sweep
# still leaves data. Each run's output is compared with plain mmap's
# (`identical` column). The full logs go to results/raw/tune_*.log.
# Takes about 40 minutes with RUNS=2. Run it on an idle VM.
#
# -c (confirm): instead, run only the finalists, 3 prefetch threads with
# chunk 4M and depth {1, 2}, RUNS times each (default 3), to tell apart
# settings the main sweep left within noise. Writes
# results/tune_pager_confirm.csv by default.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp/build/bin/llama-completion"
MODEL="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"
SHIM="$ROOT/build/liblayerpager.so"
runs=""
csv=""
confirm=0
while getopts "r:o:c" opt; do
  case "$opt" in
    r) runs="$OPTARG" ;;
    o) csv="$OPTARG" ;;
    c) confirm=1 ;;
    *) sed -n '4p' "$0" | sed 's/^# //' >&2; exit 1 ;;
  esac
done
[[ -n "$runs" ]] || runs=$((confirm ? 3 : 2))
if [[ -z "$csv" ]]; then
  if ((confirm)); then csv="$ROOT/results/tune_pager_confirm.csv"; else csv="$ROOT/results/tune_pager.csv"; fi
fi
for f in "$LLAMA" "$MODEL" "$SHIM"; do
  [[ -e "$f" ]] || { echo "missing $f" >&2; exit 2; }
done
mkdir -p "$ROOT/results/raw"

args=(-m "$MODEL" -p "The operating system kernel is responsible for"
      -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap)

# Reference output from plain mmap, no cap.
ref="$(mktemp)"; trap 'rm -f "$ref"' EXIT
"$LLAMA" "${args[@]}" >"$ref" 2>/dev/null
ref_sum="$(sha256sum <"$ref" | cut -c1-16)"

[[ -s "$csv" ]] || echo "cap,budget,depth,chunk,threads,run,tok_s,prompt_ms_per_tok,peak_mib,oom_kill,within_limit,faults,late_faults,read_mib,prefetch_mib,stall_ms,identical" >"$csv"

one() {   # cap budget depth chunk threads run
  local log="$ROOT/results/raw/tune_${1%\%}_d$3_c$4_t$5_r$6.log" out
  out="$(mktemp)"
  "$ROOT/scripts/bench/drop_caches.sh" >/dev/null
  "$ROOT/scripts/bench/run_limited.sh" "$1" env LD_PRELOAD="$SHIM" LP_MODEL="$MODEL" LP_BUDGET="$2" \
      LP_PREFETCH_DEPTH="$3" LP_IO_CHUNK="$4" LP_IO_THREADS="$5" "$LLAMA" "${args[@]}" >"$out" 2>"$log" || true
  local same=no
  [[ "$(sha256sum <"$out" | cut -c1-16)" == "$ref_sum" ]] && same=yes
  rm -f "$out"
  python3 - "$log" "$1" "$2" "$3" "$4" "$5" "$6" "$same" >>"$csv" <<'EOF'
import re, sys
log, cap, budget, depth, chunk, threads, run, same = sys.argv[1:]
t = open(log, errors="replace").read()
def g(pat, default=""):
    m = re.search(pat, t)
    return m.group(1) if m else default
tok = re.findall(r"common_perf_print:\s+eval time =.*?([\d.]+) tokens per second", t)
pp = re.findall(r"prompt eval time =.*?\(\s*([\d.]+) ms per token", t)
row = [cap, budget, depth, chunk, threads, run,
       tok[-1] if tok else "", pp[-1] if pp else "",
       g(r"(?m)^peak_mib: (\S+)", ""), g(r"(?m)^oom_kill: (\S+)", ""), g(r"(?m)^within_limit: (\S+)", ""),
       g(r"layerpager: faults=(\d+)"), g(r" late=(\d+)"), g(r" read=([\d.]+) MiB"),
       g(r"\(prefetch ([\d.]+) MiB\)"), g(r" stall=([\d.]+) ms"), same]
print(",".join(row))
EOF
  tail -1 "$csv"
}

for cap_budget in "25% 375M" "50% 875M" "75% 1375M"; do
  read -r cap budget <<<"$cap_budget"
  for r in $(seq 1 "$runs"); do
    if ((confirm)); then
      for depth in 1 2; do one "$cap" "$budget" "$depth" 4M 3 "$r"; done
      continue
    fi
    for depth in 1 2; do
      for chunk in 1M 2M 4M 8M; do one "$cap" "$budget" "$depth" "$chunk" 2 "$r"; done
    done
    for threads in 1 3; do one "$cap" "$budget" 2 4M "$threads" "$r"; done
  done
done
echo "done: $csv"
