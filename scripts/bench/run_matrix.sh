#!/usr/bin/env bash
# Run the experiment matrix (#11): configs x memory limits x N cold-cache runs.
#
# Usage: scripts/bench/run_matrix.sh [-n RUNS] [-c "CONFIGS"] [-l "LIMITS"] [-o DIR] [-S SEED] [-d]
#   -n RUNS     runs per cell (default 10)
#   -c CONFIGS  any of: mmap madvise layerpager (default: all three)
#   -l LIMITS   percents of the model file (default: "25 50 75")
#   -o DIR      output root (default: results/raw)
#   -S SEED     seed for the run order (default 501)
#   -d          dry run: print the order and commands, run nothing
#
# Every run: drop_caches.sh, then llama-completion with the baseline 1
# arguments under run_limited.sh <limit>%, with build/libtoken_timer.so
# preloaded (plus the config's own shim). Each run gets its own folder:
#   DIR/<config>/<limit>/<run>/   e.g. results/raw/madvise/50/03/
#     cmd.txt      the exact command
#     out.txt      llama.cpp's stdout (the generated text)
#     log.txt      stderr: llama.cpp, the shims' stats, time -v, run_limited's summary
#     tokens.csv   one row per forward pass (#9)
#     metrics.txt  key: value lines: run_limited's summary (#10), the token
#                  stats, the pager's own counters, and whether the output
#                  matches the reference
#     done         written last. A folder without it is an unfinished run.
#
# Order: run 1 of every cell, then run 2 of every cell, and so on. Within each
# round the cells are shuffled (the same way every time for a given seed), so
# slow drift on the VM spreads over every config instead of hitting one.
#
# Resume: just run it again with the same options. Finished runs are skipped,
# and an unfinished run's folder is deleted and run again.
#
# Reference output: DIR/reference.out, plain mmap with no cap, made on the
# first call. Every run's out.txt is compared to it (identical: yes/no).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MODEL="models/qwen2.5-3b-instruct-q4_k_m.gguf"
LLAMA="third_party/llama.cpp/build/bin/llama-completion"
# Baseline 1's arguments (src/tools/baseline_mmap.c, docs/experiment-plan.md)
ARGS=(-m "$MODEL" -p "The operating system kernel is responsible for"
      -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap)
TIMER="$ROOT/build/libtoken_timer.so"
MADVISE="$ROOT/build/libmadvise_shim.so"
PAGER="$ROOT/build/liblayerpager.so"

runs=10 configs="mmap madvise layerpager" limits="25 50 75" out="results/raw" seed=501 dry=0
usage() { sed -n '4,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
while getopts "n:c:l:o:S:dh" o; do
  case "$o" in
    n) runs="$OPTARG" ;; c) configs="$OPTARG" ;; l) limits="$OPTARG" ;;
    o) out="$OPTARG" ;; S) seed="$OPTARG" ;; d) dry=1 ;; *) usage ;;
  esac
done
[[ "$runs" =~ ^[1-9][0-9]*$ ]] || { echo "bad -n: $runs" >&2; exit 2; }
for c in $configs; do
  [[ "$c" =~ ^(mmap|madvise|layerpager)$ ]] || { echo "unknown config: $c" >&2; exit 2; }
done
for l in $limits; do
  [[ "$l" =~ ^[0-9]+$ && "$l" -ge 1 && "$l" -le 100 ]] || { echo "bad limit: $l (a percent, e.g. 50)" >&2; exit 2; }
done

for f in "$LLAMA" "$MODEL" "$TIMER" "$MADVISE" "$PAGER"; do
  [[ -e "$f" ]] || { echo "missing $f (run make / scripts/env/build_llama.sh)" >&2; exit 1; }
done
model_size=$(stat -c %s "$MODEL")

# LayerPager's settings per cap, tuned in #21 (docs/design.md, "Tuning"):
# LP_BUDGET = cap - 125 MiB rounded down to 25 MiB (375M / 875M / 1375M at
# 25 / 50 / 75%), prefetch depth 2 at 75% and above, else 1.
lp_env() {
  local pct=$1 cap_mib budget depth=1
  cap_mib=$(( model_size * pct / 100 / 1048576 ))
  budget=$(( (cap_mib - 125) / 25 * 25 ))
  (( pct >= 75 )) && depth=2
  echo "LP_MODEL=$MODEL LP_BUDGET=${budget}M LP_PREFETCH_DEPTH=$depth LP_IO_THREADS=3 LP_IO_CHUNK=4M"
}

# The command for one run, one word per line (so it can be read into an array).
run_cmd() {
  local config=$1 pct=$2 dir=$3
  local -a e=(env)
  case "$config" in
    mmap)       e+=("LD_PRELOAD=$TIMER") ;;
    madvise)    e+=("LD_PRELOAD=$MADVISE $TIMER" "MA_MODEL=$MODEL") ;;
    layerpager) e+=("LD_PRELOAD=$PAGER $TIMER"); read -ra lp <<<"$(lp_env "$pct")"; e+=("${lp[@]}") ;;
  esac
  local abs="$dir"; [[ "$abs" == /* ]] || abs="$ROOT/$dir"
  e+=("TT_CSV=$abs/tokens.csv" "$LLAMA" "${ARGS[@]}")
  printf '%s\n' scripts/bench/run_limited.sh -s "$dir/limited.txt" "$pct%" "${e[@]}"
}

# Cells in a seeded shuffle, different for each round.
round_order() {
  local r=$1
  for c in $configs; do for l in $limits; do echo "$c $l"; done; done |
    awk -v s="$((seed * 1000 + r))" 'BEGIN { srand(s) } { printf "%.12f %s\n", rand(), $0 }' |
    sort -k1,1 | cut -d' ' -f2-
}

n_cells=$(( $(wc -w <<<"$configs") * $(wc -w <<<"$limits") ))
total=$(( n_cells * runs ))

if (( !dry )); then
  mkdir -p "$out"
  sudo -v
  # What this call ran on (#23); appended, so a resumed matrix keeps every VM.
  { echo "=== run_matrix.sh -n $runs -c \"$configs\" -l \"$limits\" -S $seed"; scripts/bench/record_env.sh; } >>"$out/env.txt"
  if [[ ! -s "$out/reference.out" ]]; then
    echo "making $out/reference.out (plain mmap, no cap) ..."
    "$LLAMA" "${ARGS[@]}" >"$out/reference.out.tmp" 2>/dev/null
    mv "$out/reference.out.tmp" "$out/reference.out"
  fi
fi

# Ctrl-C: stop right after the current command returns, before its folder
# gets metrics or `done`, so the next call runs it again.
interrupted() { echo "interrupted: ${dir:-} is unfinished and will be rerun" >&2; exit 130; }
trap interrupted INT TERM

k=0 done_now=0 skipped=0 failed=0
started=$(date +%s)
for (( r = 1; r <= runs; r++ )); do
  while read -r config pct; do
    k=$(( k + 1 ))
    dir="$out/$config/$pct/$(printf '%02d' "$r")"
    tag="[$k/$total] $config $pct% run $r"
    if [[ -f "$dir/done" ]]; then skipped=$(( skipped + 1 )); continue; fi
    mapfile -t cmd < <(run_cmd "$config" "$pct" "$dir")
    if (( dry )); then
      echo "$tag: ${cmd[*]}"
      continue
    fi

    rm -rf "$dir"           # an unfinished run from before, if any
    mkdir -p "$dir"
    printf '%q ' "${cmd[@]}" >"$dir/cmd.txt"; echo >>"$dir/cmd.txt"
    scripts/bench/drop_caches.sh >/dev/null
    t_start=$(date -Is)
    set +e
    "${cmd[@]}" >"$dir/out.txt" 2>"$dir/log.txt"
    rc=$?
    set -e
    (( rc == 130 || rc == 143 )) && interrupted   # run_limited.sh got the Ctrl-C

    # metrics.txt: what this run was, run_limited's summary, then extras.
    {
      echo "config: $config"; echo "limit_pct: $pct"; echo "run: $r"; echo "started: $t_start"
      cat "$dir/limited.txt" 2>/dev/null || echo "exit_code: $rc"
      cmp -s "$dir/out.txt" "$out/reference.out" && echo "identical: yes" || echo "identical: no"
      if [[ -s "$dir/tokens.csv" ]]; then
        scripts/analysis/token_stats.py --csv "$dir/tokens.csv" |
          awk -F, 'NR == 1 { for (i = 2; i <= NF; i++) h[i] = $i } NR == 2 { for (i = 2; i <= NF; i++) print h[i] ": " $i }'
      fi
      # LayerPager's own counters (its faults are not in major_faults, #10)
      sed -n 's/^layerpager: faults=\([0-9]*\) read=\([0-9.]*\) MiB.*/lp_faults: \1\nlp_read_mib: \2/p' "$dir/log.txt"
    } >"$dir/metrics.txt"
    rm -f "$dir/limited.txt"

    get() { awk -F': ' -v k="$1" '$1 == k { print $2 }' "$dir/metrics.txt"; }
    note=""
    [[ "$(get exit_code)" == 0 ]] || { note+=" EXIT=$(get exit_code)"; failed=$(( failed + 1 )); }
    [[ "$(get oom_kill)" == 0 ]] || note+=" OOM"
    [[ "$(get identical)" == yes ]] || note+=" OUTPUT-DIFFERS"
    date -Is >"$dir/done"
    done_now=$(( done_now + 1 ))

    el=$(( $(date +%s) - started )); left=$(( total - k ))
    printf '%s: %s tok/s, p99 %s ms, peak %s MiB, read %s MiB%s  (eta %dm)\n' "$tag" \
      "$(get tok_s)" "$(get p99_ms | cut -d. -f1)" "$(get peak_mib)" "$(get read_mib)" "$note" \
      $(( el * left / done_now / 60 ))
  done < <(round_order "$r")
done

(( dry )) && exit 0
echo "finished: $done_now run, $skipped already done, $failed with a nonzero exit. Results in $out/"
echo "summary: scripts/analysis/collect_runs.py $out > results/runs.csv"
