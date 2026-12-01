#!/usr/bin/env bash
# Check that run_limited.sh really enforces the memory cap (#6).
#
# Usage: scripts/bench/verify_limit.sh [file-to-read]
#   The file read test uses the main model by default. Keep it on local disk.
#
#  1. anon under cap:  allocate 100 MB under a 200M cap  -> runs, no OOM
#  2. anon over cap:   allocate 400 MB under a 200M cap  -> OOM-killed (swap is off)
#  3. file over cap:   read a >1 GB file under a 200M cap, cold cache
#                      -> finishes, cache reclaimed (max_events > 0), no OOM
#  4. percent limit:   50% == half the model file size
# Every test also checks peak memory stayed at or under the cap.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RL="$ROOT/scripts/bench/run_limited.sh"
model="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"
file="${1:-$model}"
fails=0

# Run under a cap, keep only the summary block, and load it as variables.
run() {
  local out
  out="$("$RL" "$@" 2>&1 >/dev/null | sed -n '/^=== run_limited ===$/,$p')"
  limit_bytes= exit_code= oom_kill= max_events= peak_bytes= within_limit=
  eval "$(sed -n 's/^\([a-z_]*\): \(.*\)$/\1="\2"/p' <<<"$out")"
  echo "    exit=$exit_code oom_kill=$oom_kill max_events=$max_events peak=$((peak_bytes/1048576))MiB limit=$((limit_bytes/1048576))MiB"
}
check() {  # check <name> <condition>
  if eval "$2"; then echo "  PASS  $1"; else echo "  FAIL  $1  ($2)"; fails=$((fails+1)); fi
}

echo "1. anon under cap (100 MB in 200M)"
run 200M python3 -c 'x = b"x" * (100 << 20)'
check "runs to completion"   '[[ $exit_code == 0 && $oom_kill == 0 ]]'
check "peak within limit"    '[[ $within_limit == yes ]]'

echo "2. anon over cap (400 MB in 200M)"
run 200M python3 -c 'x = b"x" * (400 << 20)'
check "OOM-killed"           '[[ $exit_code == 137 && $oom_kill -ge 1 ]]'
check "peak within limit"    '[[ $within_limit == yes ]]'

echo "3. file read over cap (200M, cold cache): $file"
if [[ -f "$file" ]]; then
  size=$(stat -c %s "$file")
  check "file is bigger than the cap" '[[ $size -gt $((1 << 30)) ]]'
  "$ROOT/scripts/bench/drop_caches.sh" >/dev/null
  run 200M cat "$file"
  check "finishes, no OOM"     '[[ $exit_code == 0 && $oom_kill == 0 ]]'
  check "cache was reclaimed"  '[[ $max_events -gt 0 ]]'
  check "peak within limit"    '[[ $within_limit == yes ]]'
else
  echo "  SKIP  no file (run scripts/env/get_model.sh or pass a path)"
fi

echo "4. percent limit (50% of model)"
if [[ -f "$model" ]]; then
  run 50% true
  check "50% == size/2"        "[[ \$limit_bytes == $(( $(stat -c %s "$model") / 2 )) ]]"
else
  echo "  SKIP  model not downloaded"
fi

echo
(( fails == 0 )) && echo "ALL PASS: memory cap is enforced" || echo "$fails check(s) FAILED"
exit $(( fails > 0 ))
