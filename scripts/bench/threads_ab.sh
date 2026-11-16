#!/usr/bin/env bash
# Compare llama.cpp thread counts on one config under one cap (#25), to see
# whether a config is CPU-bound: if fewer compute threads make it faster,
# the threads were competing for the vCPUs with something else (for
# LayerPager, its prefetch threads' UFFDIO_COPY).
#
# Usage: scripts/bench/threads_ab.sh [-n ROUNDS] [-l CAP] [-c CONFIG] THREADS... > results/threads_ab_50.csv
#   -n ROUNDS  runs per thread count (default 4)
#   -l CAP     percent of the model file (default 50)
#   -c CONFIG  mmap, madvise or layerpager (default layerpager, with the
#              #21 settings run_matrix.sh uses for that cap)
#   e.g. scripts/bench/threads_ab.sh 4 3
#
# Each round runs every thread count once, cold cache, under run_limited.sh;
# the order alternates between rounds. Then each thread count runs ROUNDS
# times with no cap and a warm cache (config "compute"): its compute time.
# Prints CSV: config, cap, threads, round, ms_per_token, tok_s, peak_mib,
# oom_kill, exit_code, identical, user_s, sys_s, cpu_pct, lp_stall_ms.
# ms_per_token is llama.cpp's own eval time per generated token.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
MODEL="models/qwen2.5-3b-instruct-q4_k_m.gguf"
LLAMA="third_party/llama.cpp/build/bin/llama-completion"
REF="results/raw/reference.out"     # run_matrix.sh's uncapped reference output

rounds=4 cap=50 config=layerpager
while getopts "n:l:c:h" o; do
  case "$o" in
    n) rounds="$OPTARG" ;; l) cap="$OPTARG" ;; c) config="$OPTARG" ;;
    *) sed -n '7,13p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
(( $# >= 1 )) || { echo "give one or more thread counts, e.g. 4 3" >&2; exit 2; }
threads=("$@")
[[ "$config" =~ ^(mmap|madvise|layerpager)$ ]] || { echo "unknown config: $config" >&2; exit 2; }
[[ -s "$REF" ]] || echo "note: no $REF, so identical will be empty" >&2

# The config's preload, as in run_matrix.sh (LayerPager: #21's settings).
model_size=$(stat -c %s "$MODEL")
pre=()
case "$config" in
  madvise) pre=("LD_PRELOAD=$ROOT/build/libmadvise_shim.so" "MA_MODEL=$MODEL") ;;
  layerpager)
    cap_mib=$(( model_size * cap / 100 / 1048576 ))
    depth=1; (( cap >= 75 )) && depth=2
    pre=("LD_PRELOAD=$ROOT/build/liblayerpager.so" "LP_MODEL=$MODEL"
         "LP_BUDGET=$(( (cap_mib - 125) / 25 * 25 ))M" "LP_PREFETCH_DEPTH=$depth"
         "LP_IO_THREADS=3" "LP_IO_CHUNK=4M") ;;
esac

args() { echo "-m $MODEL -n 32 --ignore-eos -t $1 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap"; }
PROMPT="The operating system kernel is responsible for"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

# A "key: value" line of run_limited's summary.
field() { sed -n "s/^$2: //p" "$1" | head -1; }
row() {   # <config> <cap> <threads> <round> <log> <out>
  local log=$5 out=$6 line ms tok id=""
  line=$(grep -h ' eval time' "$log" | grep -v prompt | head -1)
  ms=$(sed -n 's/.*( *\([0-9.]*\) ms per token.*/\1/p' <<<"$line")
  tok=$(sed -n 's/.*, *\([0-9.]*\) tokens per second.*/\1/p' <<<"$line")
  [[ -s "$REF" ]] && { cmp -s "$out" "$REF" && id=yes || id=no; }
  echo "$1,$2,$3,$4,$ms,$tok,$(field "$log" peak_mib),$(field "$log" oom_kill),$(field "$log" exit_code),$id,$(
    sed -n 's/^\s*User time (seconds): //p' "$log"),$(sed -n 's/^\s*System time (seconds): //p' "$log"),$(
    sed -n 's/^\s*Percent of CPU this job got: \([0-9]*\)%/\1/p' "$log"),$(
    sed -n 's/^layerpager: faults=.* stall=\([0-9.]*\) ms.*/\1/p' "$log")"
}

sudo -v
echo "config,cap,threads,round,ms_per_token,tok_s,peak_mib,oom_kill,exit_code,identical,user_s,sys_s,cpu_pct,lp_stall_ms"
for (( r = 1; r <= rounds; r++ )); do
  order=("${threads[@]}")
  (( r % 2 == 0 )) && order=($(printf '%s\n' "${threads[@]}" | tac))
  for t in "${order[@]}"; do
    scripts/bench/drop_caches.sh >/dev/null
    # shellcheck disable=SC2046
    scripts/bench/run_limited.sh "$cap%" env "${pre[@]}" "$LLAMA" $(args "$t") -p "$PROMPT" \
      >"$tmp/out" 2>"$tmp/log" || true
    row "$config" "$cap" "$t" "$r" "$tmp/log" "$tmp/out"
  done
done

cat "$MODEL" >/dev/null     # warm cache, no cap: compute time only
for (( r = 1; r <= rounds; r++ )); do
  for t in "${threads[@]}"; do
    # shellcheck disable=SC2046
    /usr/bin/time -v "$LLAMA" $(args "$t") -p "$PROMPT" >"$tmp/out" 2>"$tmp/log" || true
    row compute none "$t" "$r" "$tmp/log" "$tmp/out"
  done
done
