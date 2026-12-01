#!/usr/bin/env bash
# Check that llama.cpp generates exactly the same text on LayerPager as on
# plain mmap (#17).
#
# Usage: scripts/bench/check_identical.sh [LIMIT BUDGET]
#   no arguments   both runs without a memory cap
#   LIMIT BUDGET   the LayerPager run goes through run_limited.sh LIMIT with
#                  LP_BUDGET=BUDGET, e.g. "50% 850M"
#
# Both runs use baseline 1's llama-completion command (the same arguments as
# src/tools/baseline_mmap.c). The page cache is dropped before the LayerPager
# run, and afterwards the script counts how many of the model's pages are in
# the page cache: O_DIRECT should leave it at (almost) none. Prints the
# pager's stats, llama.cpp's timings and, with a cap, run_limited's summary.
# Exits 0 if the two outputs are byte-for-byte identical.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp/build/bin/llama-completion"
MODEL="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"
SHIM="$ROOT/build/liblayerpager.so"
limit="${1:-}"; budget="${2:-}"
if [[ -n "$limit" && -z "$budget" ]]; then
  sed -n '6,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2
fi
for f in "$LLAMA" "$MODEL" "$SHIM"; do
  [[ -e "$f" ]] || { echo "missing $f (scripts/env/build_llama.sh, scripts/env/get_model.sh, make)" >&2; exit 2; }
done

args=(-m "$MODEL" -p "The operating system kernel is responsible for"
      -n 32 --ignore-eos -t 4 -s 42 -c 512 -no-cnv --no-repack --load-mode mmap)
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

cached_pages() {   # how many of the file's pages are in the page cache
  python3 - "$1" <<'EOF'
import ctypes, mmap, os, sys
with open(sys.argv[1], "rb") as f:
    size = os.fstat(f.fileno()).st_size
    mm = mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY)
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vec = (ctypes.c_ubyte * pages)()
    buf = ctypes.c_char.from_buffer(mm)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    rc = libc.mincore(ctypes.addressof(buf), size, vec)
    del buf
    mm.close()
    if rc:
        sys.exit("mincore failed: " + os.strerror(ctypes.get_errno()))
    print(f"{sum(v & 1 for v in vec)} of {pages}")
EOF
}

echo "== plain mmap (no cap)"
"$LLAMA" "${args[@]}" >"$tmp/plain.out" 2>"$tmp/plain.err" || { tail -5 "$tmp/plain.err"; exit 1; }
grep -E 'eval time' "$tmp/plain.err" | sed 's/^.*common_perf_print: */  /'

echo "== LayerPager${limit:+ (cap $limit, LP_BUDGET=$budget)}"
"$ROOT/scripts/bench/drop_caches.sh" >/dev/null
run=(env LD_PRELOAD="$SHIM" LP_MODEL="$MODEL" ${budget:+LP_BUDGET="$budget"} "$LLAMA" "${args[@]}")
status=0
if [[ -n "$limit" ]]; then
  "$ROOT/scripts/bench/run_limited.sh" "$limit" "${run[@]}" >"$tmp/lp.out" 2>"$tmp/lp.err" || status=$?
else
  "${run[@]}" >"$tmp/lp.out" 2>"$tmp/lp.err" || status=$?
fi
grep -E '^layerpager:|eval time' "$tmp/lp.err" | sed 's/^.*common_perf_print: */  /; s/^layerpager:/  layerpager:/'
[[ -n "$limit" ]] && grep -E '^(limit_bytes|exit_code|oom_kill|max_events|peak_mib|within_limit):' "$tmp/lp.err" | sed 's/^/  /'
echo "  model pages in the page cache after the run: $(cached_pages "$MODEL")"
if [[ $status -ne 0 ]]; then
  echo "FAIL: the LayerPager run exited with $status" >&2
  tail -5 "$tmp/lp.err" >&2
  exit 1
fi

if cmp -s "$tmp/plain.out" "$tmp/lp.out"; then
  echo "IDENTICAL: $(wc -c <"$tmp/lp.out") bytes of output match plain mmap"
else
  echo "DIFFERENT output:" >&2
  diff <(cat "$tmp/plain.out") <(cat "$tmp/lp.out") >&2 || true
  exit 1
fi
