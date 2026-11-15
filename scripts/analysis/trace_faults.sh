#!/usr/bin/env bash
# Trace kernel-side page fault handling during one llama-completion run (#22).
#
# Usage: scripts/analysis/trace_faults.sh <mmap|layerpager> <25%|50%|75%|none>
#
# Starts scripts/analysis/fault_latency.bt (bpftrace, as root), runs baseline
# 1's llama-completion command once with a cold cache, under run_limited.sh at
# the given cap ("none" = no cap), and stops the trace when the run ends.
# The layerpager config uses the settings tuned in #21. The report goes to
# results/fault_trace_<config>_<cap>.txt: a header (kernel, command, tok/s,
# run_limited summary), then the trace.
#
# Runs on the stock kernel: bpftrace's fentry/fexit probes use the kernel's
# BTF, so no custom kernel is needed. bpftrace runs from /tmp, because root
# can't read or write the NFS-mounted repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp/build/bin/llama-completion"
MODEL="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"
SHIM="$ROOT/build/liblayerpager.so"
config="${1:-}"; cap="${2:-}"
case "$config" in mmap|layerpager) ;; *) sed -n '4p' "$0" | sed 's/^# //' >&2; exit 2 ;; esac
declare -A budget=([25%]=375M [50%]=875M [75%]=1375M [none]=0) depth=([25%]=1 [50%]=1 [75%]=2 [none]=2)
[[ -n "${budget[$cap]:-}" ]] || { sed -n '4p' "$0" | sed 's/^# //' >&2; exit 2; }
command -v bpftrace >/dev/null || { echo "bpftrace missing: sudo apt install bpftrace" >&2; exit 2; }

args=(-m "$MODEL" -p "The operating system kernel is responsible for"
      -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap)
run=("$LLAMA" "${args[@]}")
if [[ "$config" == layerpager ]]; then
  run=(env LD_PRELOAD="$SHIM" LP_MODEL="$MODEL" LP_BUDGET="${budget[$cap]}" LP_PREFETCH_DEPTH="${depth[$cap]}"
       LP_IO_THREADS=3 LP_IO_CHUNK=4M "${run[@]}")
fi
[[ "$cap" == none ]] || run=("$ROOT/scripts/bench/run_limited.sh" "$cap" "${run[@]}")

work="$(mktemp -d /tmp/trace_faults.XXXXXX)"
chmod 755 "$work"
bt="$work/fault_latency.bt"
cp "$ROOT/scripts/analysis/fault_latency.bt" "$bt"
chmod 644 "$bt"
trap 'sudo pkill -INT -f "bpftrace $bt" 2>/dev/null || true; rm -rf "$work"' EXIT

(cd /tmp && sudo bpftrace "$bt" >"$work/trace.txt" 2>&1) &
for _ in $(seq 1 240); do
  grep -q -E 'tracing page faults|ERROR' "$work/trace.txt" 2>/dev/null && break
  sleep 0.5
done
grep -q 'tracing page faults' "$work/trace.txt" || { cat "$work/trace.txt" >&2; exit 1; }

"$ROOT/scripts/bench/drop_caches.sh" >/dev/null
"${run[@]}" >/dev/null 2>"$work/run.txt" || true

sudo pkill -INT -f "bpftrace $bt"
wait || true

out="$ROOT/results/fault_trace_${config}_${cap%\%}.txt"
{
  echo "# fault_trace: config=$config cap=$cap kernel=$(uname -r) date=$(date -u +%Y-%m-%dT%H:%MZ)"
  echo "# command: ${run[*]}"
  grep -E 'common_perf_print: +(prompt )?eval time' "$work/run.txt" | sed 's/^.*common_perf_print: */# /'
  grep -E '^layerpager: (faults|resident)' "$work/run.txt" | sed 's/^/# /' || true
  grep -E '^(limit_bytes|exit_code|oom_kill|peak_mib|within_limit):' "$work/run.txt" | sed 's/^/# /' || true
  grep -v -E '^Attaching|^tracing page faults' "$work/trace.txt" | cat -s
} >"$out"
echo "wrote $out"
