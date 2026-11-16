#!/usr/bin/env bash
# Two models sharing one memory budget (#26): two llama.cpp processes in one
# cgroup, each serving its own model file, under a cap on both together.
#
# Usage: scripts/bench/run_shared.sh [-n RUNS] [-c "CONFIGS"] [-l "LIMITS"] [-t THREADS] [-o DIR] [-S SEED] [-d]
#   -n RUNS     runs per cell (default 5)
#   -c CONFIGS  any of: mmap madvise layerpager (default: all three)
#   -l LIMITS   percents of BOTH model files together (default: "25 50 75")
#   -t THREADS  llama.cpp threads per process (default 2: 4 in all, like the
#               single-model matrix's -t 4)
#   -o DIR      output root (default: results/raw/shared)
#   -S SEED     seed for the run order (default 501)
#   -d          dry run: print the order and commands, run nothing
#
# The second model is a byte-identical copy of the first, made on the first
# call (models/<name>.copy.gguf). It's a separate file, so the two processes
# share no page cache: for memory they are two different 2 GB models, while
# both keep the same compute time and the same reference output.
#
# Every run: drop_caches.sh, then run_limited.sh <cap> with both processes
# started together inside it, both running baseline 1's arguments (with -t
# THREADS) on their own model. Configs are the matrix's (#11), per process:
#   mmap        timer only
#   madvise     libmadvise_shim.so on the process's own model
#   layerpager  liblayerpager.so on the process's own model, with #21's
#               settings for HALF the cap: LP_BUDGET = cap/2 - 125 MiB rounded
#               down to 25 MiB, depth 2 at 75% and above. The two pagers don't
#               coordinate; each stays inside its half.
#
# Each run gets DIR/<config>/<limit>/<run>/:
#   a/, b/       each process's out.txt, log.txt (stderr) and tokens.csv
#   cmd.txt      the command
#   log.txt      run_limited's stderr: time -v of both processes together
#   metrics.txt  key: value. The cgroup's summary (cap, peak, OOM, bytes read
#                for both), then each process's token stats and pager counters
#                as a_* / b_*, a_identical / b_identical, and identical: yes
#                when both match the reference
#   done         written last
# Resume and order work like run_matrix.sh. Collect with
#   scripts/analysis/summarize_shared.py --collect DIR
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MODEL_A="models/qwen2.5-3b-instruct-q4_k_m.gguf"
MODEL_B="models/qwen2.5-3b-instruct-q4_k_m.copy.gguf"
LLAMA="third_party/llama.cpp/build/bin/llama-completion"
TIMER="$ROOT/build/libtoken_timer.so"
MADVISE="$ROOT/build/libmadvise_shim.so"
PAGER="$ROOT/build/liblayerpager.so"
PROMPT="The operating system kernel is responsible for"

# Hidden mode, run inside the cgroup: start both processes, wait for both.
# Exits with the first nonzero exit code (137 if either was OOM-killed).
if [[ "${1:-}" == "--pair" ]]; then
  shift
  rc=0 pids=()
  for p in a b; do
    mapfile -t cmd <"$1/$p/cmd"     # one word per line (LD_PRELOAD holds a space)
    "${cmd[@]}" -p "$PROMPT" >"$1/$p/out.txt" 2>"$1/$p/log.txt" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || { s=$?; (( rc )) || rc=$s; }
  done
  exit "$rc"
fi

runs=5 configs="mmap madvise layerpager" limits="25 50 75" threads=2 out="results/raw/shared" seed=501 dry=0
usage() { sed -n '5,13p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
while getopts "n:c:l:t:o:S:dh" o; do
  case "$o" in
    n) runs="$OPTARG" ;; c) configs="$OPTARG" ;; l) limits="$OPTARG" ;; t) threads="$OPTARG" ;;
    o) out="$OPTARG" ;; S) seed="$OPTARG" ;; d) dry=1 ;; *) usage ;;
  esac
done
[[ "$runs" =~ ^[1-9][0-9]*$ ]] || { echo "bad -n: $runs" >&2; exit 2; }
[[ "$threads" =~ ^[1-9][0-9]*$ ]] || { echo "bad -t: $threads" >&2; exit 2; }
for c in $configs; do
  [[ "$c" =~ ^(mmap|madvise|layerpager)$ ]] || { echo "unknown config: $c" >&2; exit 2; }
done
for l in $limits; do
  [[ "$l" =~ ^[0-9]+$ && "$l" -ge 1 && "$l" -le 100 ]] || { echo "bad limit: $l (a percent, e.g. 50)" >&2; exit 2; }
done
for f in "$LLAMA" "$MODEL_A" "$TIMER" "$MADVISE" "$PAGER"; do
  [[ -e "$f" ]] || { echo "missing $f (run make / scripts/env/build_llama.sh)" >&2; exit 1; }
done
model_size=$(stat -c %s "$MODEL_A")
if (( !dry )) && [[ "$(stat -c %s "$MODEL_B" 2>/dev/null)" != "$model_size" ]]; then
  echo "making $MODEL_B (a copy of $MODEL_A, a separate file for the second process) ..."
  cp "$MODEL_A" "$MODEL_B.tmp" && mv "$MODEL_B.tmp" "$MODEL_B"
fi
ARGS=(-n 32 --ignore-eos -t "$threads" -s 42 -c 512 -no-cnv --no-repack --load-mode mmap)

cap_bytes() { echo $(( 2 * model_size * $1 / 100 )); }

# One process's command, one word per line: env, its shims' settings, llama.cpp.
proc_cmd() {   # <config> <pct> <model> <abs dir for its tokens.csv>
  local config=$1 pct=$2 model=$3 dir=$4 half_mib budget depth=1
  local -a e=(env)
  case "$config" in
    mmap)       e+=("LD_PRELOAD=$TIMER") ;;
    madvise)    e+=("LD_PRELOAD=$MADVISE $TIMER" "MA_MODEL=$model") ;;
    layerpager)
      half_mib=$(( $(cap_bytes "$pct") / 2 / 1048576 ))
      budget=$(( (half_mib - 125) / 25 * 25 ))
      (( pct >= 75 )) && depth=2
      e+=("LD_PRELOAD=$PAGER $TIMER" "LP_MODEL=$model" "LP_BUDGET=${budget}M" "LP_PREFETCH_DEPTH=$depth"
          "LP_IO_THREADS=3" "LP_IO_CHUNK=4M") ;;
  esac
  printf '%s\n' "${e[@]}" "TT_CSV=$dir/tokens.csv" "$LLAMA" -m "$model" "${ARGS[@]}"
}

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
  { echo "=== run_shared.sh -n $runs -c \"$configs\" -l \"$limits\" -t $threads -S $seed"; scripts/bench/record_env.sh -q; } >>"$out/env.txt"
  if [[ ! -s "$out/reference.out" ]]; then
    echo "making $out/reference.out (plain mmap, no cap, one process, -t $threads) ..."
    "$LLAMA" -m "$MODEL_A" "${ARGS[@]}" -p "$PROMPT" >"$out/reference.out.tmp" 2>/dev/null
    mv "$out/reference.out.tmp" "$out/reference.out"
  fi
fi

interrupted() { echo "interrupted: ${dir:-} is unfinished and will be rerun" >&2; exit 130; }
trap interrupted INT TERM

k=0 done_now=0 failed=0
started=$(date +%s)
for (( r = 1; r <= runs; r++ )); do
  while read -r config pct; do
    k=$(( k + 1 ))
    dir="$out/$config/$pct/$(printf '%02d' "$r")"
    tag="[$k/$total] $config $pct% run $r"
    [[ -f "$dir/done" ]] && continue
    abs="$dir"; [[ "$abs" == /* ]] || abs="$ROOT/$dir"
    cap=$(cap_bytes "$pct")
    if (( dry )); then
      echo "$tag: run_limited.sh $cap (both processes):"
      for p in a b; do
        m=$MODEL_A; [[ $p == b ]] && m=$MODEL_B
        echo "  $p: $(proc_cmd "$config" "$pct" "$m" "$abs/$p" | tr '\n' ' ')"
      done
      continue
    fi

    rm -rf "$dir"
    mkdir -p "$dir/a" "$dir/b"
    for p in a b; do
      m=$MODEL_A; [[ $p == b ]] && m=$MODEL_B
      proc_cmd "$config" "$pct" "$m" "$abs/$p" >"$dir/$p/cmd"
    done
    {
      echo "scripts/bench/run_limited.sh -s $dir/limited.txt $cap $0 --pair $abs"
      for p in a b; do
        mapfile -t w <"$dir/$p/cmd"
        echo "  $p: $(printf '%q ' "${w[@]}" -p "$PROMPT")"
      done
    } >"$dir/cmd.txt"
    scripts/bench/drop_caches.sh >/dev/null
    t_start=$(date -Is)
    set +e
    scripts/bench/run_limited.sh -s "$dir/limited.txt" "$cap" "$0" --pair "$abs" >"$dir/out.txt" 2>"$dir/log.txt"
    rc=$?
    set -e
    (( rc == 130 || rc == 143 )) && interrupted

    {
      echo "config: $config"; echo "limit_pct: $pct"; echo "run: $r"; echo "started: $t_start"; echo "threads: $threads"
      cat "$dir/limited.txt" 2>/dev/null || echo "exit_code: $rc"
      both=yes
      for p in a b; do
        if cmp -s "$dir/$p/out.txt" "$out/reference.out"; then echo "${p}_identical: yes"; else echo "${p}_identical: no"; both=no; fi
        if [[ -s "$dir/$p/tokens.csv" ]]; then
          scripts/analysis/token_stats.py --csv "$dir/$p/tokens.csv" |
            awk -F, -v p="$p" 'NR == 1 { for (i = 2; i <= NF; i++) h[i] = $i } NR == 2 { for (i = 2; i <= NF; i++) print p "_" h[i] ": " $i }'
        fi
        sed -n "s/^layerpager: faults=\([0-9]*\) read=\([0-9.]*\) MiB.* stall=\([0-9.]*\) ms.*/${p}_lp_faults: \1\n${p}_lp_read_mib: \2\n${p}_lp_stall_ms: \3/p" "$dir/$p/log.txt"
      done
      echo "identical: $both"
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
    printf '%s: a %s / b %s tok/s, peak %s MiB, read %s MiB%s  (eta %dm)\n' "$tag" \
      "$(get a_tok_s)" "$(get b_tok_s)" "$(get peak_mib)" "$(get read_mib)" "$note" \
      $(( el * left / done_now / 60 ))
  done < <(round_order "$r")
done

(( dry )) && exit 0
echo "finished: $done_now run, $failed with a nonzero exit. Results in $out/"
echo "summary: scripts/analysis/summarize_shared.py --collect $out"
