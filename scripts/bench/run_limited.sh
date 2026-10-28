#!/usr/bin/env bash
# Run a command inside a transient cgroup v2 scope with a hard memory cap.
#
# Usage: scripts/bench/run_limited.sh <limit> <command> [args...]
#   <limit> is bytes or a suffix like 512M / 1G
# Example:
#   scripts/bench/run_limited.sh 768M third_party/llama.cpp/build/bin/llama-cli -m models/x.gguf -p hi -n 32
#
# Swap is disabled for the scope so pressure shows up as page cache eviction,
# not swapping. /usr/bin/time -v reports major faults and peak RSS.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: $0 <limit> <cmd> [args...]" >&2; exit 1; }
limit="$1"; shift
exec sudo systemd-run --scope --quiet \
  -p MemoryMax="$limit" -p MemorySwapMax=0 \
  --uid="$(id -u)" --gid="$(id -g)" --setenv=HOME="$HOME" \
  /usr/bin/time -v "$@"
