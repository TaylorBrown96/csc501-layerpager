#!/usr/bin/env bash
# Measure compute time per token with no memory limit and a warm page cache:
# the compute half of the best-case bound (#12).
#
# Usage: scripts/bench/compute_time.sh [-r RUNS]
#
# Runs the baseline llama-completion command (same arguments as baseline 1,
# no cgroup) once to warm the page cache, then RUNS more times (default 5),
# and prints the generation ms/token of each run and the median. With the
# whole model in the page cache there are no major faults, so this is pure
# compute: no paging can make a token faster than this.
# Run it on an idle VM.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp/build/bin/llama-completion"
MODEL="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"
runs=5
while getopts "r:" opt; do
  case "$opt" in
    r) runs="$OPTARG" ;;
    *) sed -n '5p' "$0" | sed 's/^# //' >&2; exit 1 ;;
  esac
done
[[ -x "$LLAMA" ]] || { echo "missing $LLAMA (run scripts/env/build_llama.sh)" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "missing $MODEL (run scripts/env/get_model.sh)" >&2; exit 1; }

# Same arguments as baseline 1 (src/tools/baseline_mmap.c).
args=(-m "$MODEL" -p "The operating system kernel is responsible for"
      -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap)

tmp="$(mktemp)"; trap 'rm -f "$tmp"' EXIT
one_run() {   # prints "<gen ms/token> <prompt ms/token>"
  "$LLAMA" "${args[@]}" >"$tmp" 2>&1 || { echo "llama-completion failed:" >&2; tail -5 "$tmp" >&2; exit 1; }
  python3 - "$tmp" <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
gen = re.search(r"\beval time =.*?\(\s*([\d.]+) ms per token", text.replace("prompt eval time", "prompt_eval"))
pp = re.search(r"prompt eval time =.*?\(\s*([\d.]+) ms per token", text)
if not gen or not pp:
    sys.exit("could not find the timing lines in llama-completion's output")
print(gen.group(1), pp.group(1))
EOF
}

echo "warm-up run (fills the page cache)"
one_run >/dev/null
gens=()
for ((i = 1; i <= runs; i++)); do
  out="$(one_run)"            # a failed run stops the script here (set -e)
  read -r gen pp <<<"$out"
  printf 'run %d: generation %7.2f ms/token   prompt %7.2f ms/token\n' "$i" "$gen" "$pp"
  gens+=("$gen")
done
python3 - "${gens[@]}" <<'EOF'
import statistics, sys
v = [float(x) for x in sys.argv[1:]]
m = statistics.median(v)
print(f"\nmedian generation: {m:.2f} ms/token ({1000 / m:.2f} tokens/s), range {min(v):.2f}-{max(v):.2f}")
EOF
