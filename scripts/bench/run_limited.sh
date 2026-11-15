#!/usr/bin/env bash
# Run a command inside a cgroup v2 group with a hard memory cap, then report
# what the cgroup saw.
#
# Usage: scripts/bench/run_limited.sh [-m MODEL] [-s FILE] <limit> <command> [args...]
#   <limit>  bytes (1052466384), IEC size (512M, 1.5G), or a percent of the
#            model file size (50%). MODEL defaults to the main Qwen2.5 3B GGUF.
#   -s FILE  also write the summary block (key: value lines) to FILE
# Example: scripts/bench/run_limited.sh 50% third_party/llama.cpp/build/bin/llama-completion -m models/x.gguf ...
#
# The cgroup is made directly under /sys/fs/cgroup (no systemd), so it is
# still there after the command exits and we can read memory.peak and
# memory.events. Swap is off (memory.swap.max=0), so pressure shows up as
# page cache eviction or an OOM kill, never as swapping.
#
# After /usr/bin/time -v, prints a summary block on stderr:
#   limit_bytes, exit_code, oom_kill, max_events, peak_bytes, peak_mib, within_limit,
#   major_faults, minor_faults, read_bytes, read_mib, wall_s
# The last five come from time -v (getrusage of the command): read_bytes is
# "File system inputs" x 512, the same counter as /proc/<pid>/io read_bytes,
# and it includes O_DIRECT reads (#10).
# The script exits with the command's exit code (137 when OOM-killed).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
model="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"

usage() { sed -n '5,9p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1; }
summary_file=""
while [[ "${1:-}" == -[ms] ]]; do
  [[ $# -ge 2 ]] || usage
  case "$1" in -m) model="$2" ;; -s) summary_file="$2" ;; esac
  shift 2
done
[[ $# -ge 2 ]] || usage
limit="$1"; shift

case "$limit" in
  *%)
    pct="${limit%\%}"
    [[ "$pct" =~ ^[0-9]+$ ]] || { echo "bad percent: $limit" >&2; exit 1; }
    [[ -f "$model" ]] || { echo "model not found: $model (use -m)" >&2; exit 1; }
    bytes=$(( $(stat -c %s "$model") * pct / 100 ))
    ;;
  *) bytes="$(numfmt --from=iec "$limit")" || { echo "bad limit: $limit" >&2; exit 1; } ;;
esac

[[ -x /usr/bin/time ]] || { echo "need /usr/bin/time (sudo apt install time)" >&2; exit 1; }
sudo -v

cg="/sys/fs/cgroup/layerpager-$$"
tfile="$(mktemp)"
cleanup() {
  rm -f "$tfile"
  [[ -d "$cg" ]] || return 0
  # Kill anything left (e.g. after Ctrl-C), then remove the group.
  echo 1 | sudo tee "$cg/cgroup.kill" >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5; do sudo rmdir "$cg" 2>/dev/null && return 0; sleep 0.2; done
  echo "warning: could not remove $cg" >&2
}
trap cleanup EXIT
trap 'exit 130' INT TERM

sudo mkdir "$cg"
echo "$bytes" | sudo tee "$cg/memory.max" >/dev/null
echo 0        | sudo tee "$cg/memory.swap.max" >/dev/null

# The subshell moves itself into the group, then becomes the command, so only
# the command (and its children) is charged. sudo runs before the move.
set +e
( sudo sh -c "echo $BASHPID > $cg/cgroup.procs" && exec /usr/bin/time -v -o "$tfile" "$@" )
rc=$?
set -e
cat "$tfile" >&2   # same place in the log as before; -o keeps it out of the command's stderr

# Values from time -v; NA if it didn't get to write them.
tv() { awk -F': ' -v k="$1" 'index($0, k) { v = $NF } END { print (v == "" ? "NA" : v) }' "$tfile"; }
inblocks="$(tv 'File system inputs')"
wall="$(tv 'Elapsed (wall clock) time')"
# h:mm:ss or m:ss.ss -> seconds
wall_s="$(awk -v t="$wall" 'BEGIN { if (t == "NA") { print "NA"; exit }
  n = split(t, a, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + a[i]; printf "%.2f\n", s }')"

ev() { awk -v k="$1" '$1 == k { print $2 }' "$cg/memory.events"; }
peak="$(cat "$cg/memory.peak")"
summary() {
  echo "=== run_limited ==="
  echo "limit_bytes: $bytes"
  echo "exit_code: $rc"
  echo "oom_kill: $(ev oom_kill)"
  echo "max_events: $(ev max)"
  echo "peak_bytes: $peak"
  echo "peak_mib: $(( peak / 1048576 ))"
  echo "within_limit: $([[ $peak -le $bytes ]] && echo yes || echo no)"
  echo "major_faults: $(tv 'Major (requiring I/O) page faults')"
  echo "minor_faults: $(tv 'Minor (reclaiming a frame) page faults')"
  if [[ "$inblocks" == NA ]]; then
    echo "read_bytes: NA"; echo "read_mib: NA"
  else
    echo "read_bytes: $(( inblocks * 512 ))"; echo "read_mib: $(( inblocks * 512 / 1048576 ))"
  fi
  echo "wall_s: $wall_s"
}
summary >&2
[[ -z "$summary_file" ]] || summary | sed 1d > "$summary_file"
exit "$rc"
