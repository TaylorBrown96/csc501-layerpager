#!/usr/bin/env bash
# Live demo (#28): the same llama.cpp command under the same memory cap, first
# on plain mmap, then on LayerPager. Tokens print as they are generated, so the
# difference in speed is visible, and a summary line follows each run.
#
# Usage: scripts/bench/demo.sh [-l CAP] [-n TOKENS]
#   -l CAP     percent of the model file (default 50)
#   -n TOKENS  tokens to generate (default 16; a run is 2 more passes than this)
#
# Each run starts from a cold page cache under run_limited.sh. LayerPager uses
# the settings run_matrix.sh uses for the cap (#21).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
MODEL="models/qwen2.5-3b-instruct-q4_k_m.gguf"
LLAMA="third_party/llama.cpp/build/bin/llama-completion"
PAGER="$ROOT/build/liblayerpager.so"

cap=50 n=16
while getopts "l:n:h" o; do
  case "$o" in
    l) cap="$OPTARG" ;; n) n="$OPTARG" ;;
    *) sed -n '6,8p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done
[[ "$cap" =~ ^[0-9]+$ && "$cap" -ge 1 && "$cap" -le 100 ]] || { echo "bad -l: $cap" >&2; exit 2; }
[[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "bad -n: $n" >&2; exit 2; }
for f in "$LLAMA" "$MODEL" "$PAGER"; do
  [[ -e "$f" ]] || { echo "missing $f (run make / scripts/env/build_llama.sh)" >&2; exit 1; }
done

model_size=$(stat -c %s "$MODEL")
cap_mib=$(( model_size * cap / 100 / 1048576 ))
budget=$(( (cap_mib - 125) / 25 * 25 ))
depth=1; (( cap >= 75 )) && depth=2
ARGS=(-m "$MODEL" -p "The operating system kernel is responsible for" -n "$n" --ignore-eos
      -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap)
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
sudo -v

summary=()
run() {   # <label> <name> [VAR=value ...]
  local label=$1 name=$2; shift 2
  printf '\n== %s, cap %s%% (%s MiB) ==\n' "$label" "$cap" "$cap_mib"
  scripts/bench/drop_caches.sh >/dev/null
  scripts/bench/run_limited.sh -s "$tmp/$name.sum" "$cap%" env "$@" "$LLAMA" "${ARGS[@]}" \
    2>"$tmp/$name.log" | tee "$tmp/$name.txt"
  echo
  local tok peak read
  tok=$(grep ' eval time' "$tmp/$name.log" | grep -v prompt | sed -n 's/.*, *\([0-9.]*\) tokens per second.*/\1/p')
  peak=$(sed -n 's/^peak_mib: //p' "$tmp/$name.sum")
  read=$(sed -n 's/^read_mib: //p' "$tmp/$name.sum")
  summary+=("$(printf '%-11s %5s tok/s   peak %5s MiB of %s   read %5.1f GiB' \
    "$label" "$tok" "$peak" "$cap_mib" "$(echo "$read / 1024" | bc -l)")")
  printf '%s\n' "${summary[-1]}"
}

run "plain mmap" mmap
run "LayerPager" lp "LD_PRELOAD=$PAGER" "LP_MODEL=$MODEL" "LP_BUDGET=${budget}M" \
  "LP_PREFETCH_DEPTH=$depth" "LP_IO_THREADS=3" "LP_IO_CHUNK=4M"

printf '\n== summary ==\n'
printf '%s\n' "${summary[@]}"
cmp -s "$tmp/mmap.txt" "$tmp/lp.txt" && echo "same generated text: yes" || echo "same generated text: NO"
