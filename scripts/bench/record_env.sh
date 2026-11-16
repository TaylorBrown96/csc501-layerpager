#!/usr/bin/env bash
# Print what the experiment ran on (#23): the VM, the kernel, memory and cgroup
# settings, the llama.cpp and repo commits, the model, and the shims' builds.
#
# Usage: scripts/bench/record_env.sh [-q]
#   -q  skip the model's sha256 (it reads the whole 2 GB file, ~5 s)
#
# run_matrix.sh appends this to <out>/env.txt every time it starts, so a
# matrix that was resumed on another VM reservation records each of them.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="$ROOT/models/qwen2.5-3b-instruct-q4_k_m.gguf"
quick=0
[[ "${1:-}" == "-q" ]] && quick=1

kv() { printf '%-22s %s\n' "$1:" "$2"; }
kv date "$(date -Is)"
kv host "$(hostname)"
kv kernel "$(uname -r)"
kv os "$(. /etc/os-release && echo "$PRETTY_NAME")"
kv cpu "$(lscpu | sed -n 's/^Model name: *//p'), $(nproc) vCPU, hypervisor $(lscpu | sed -n 's/^Hypervisor vendor: *//p')"
kv memory "$(free -m | awk '/^Mem:/ { print $2 " MiB total, " $7 " MiB available" }')"
kv swap "$(free -m | awk '/^Swap:/ { print $2 " MiB (off inside the cgroup: memory.swap.max=0)" }')"
kv thp "$(cat /sys/kernel/mm/transparent_hugepage/enabled)"
kv cgroup_controllers "$(cat /sys/fs/cgroup/cgroup.subtree_control)"
kv model_disk "$(findmnt -no SOURCE,FSTYPE --target "$MODEL" | tr -s ' ')"
kv llama_cpp_commit "$(git -C "$ROOT/third_party/llama.cpp" rev-parse --short HEAD)"
kv repo_commit "$(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet HEAD -- src scripts Makefile || echo ' (with local changes)')"
kv model "$(basename "$MODEL"), $(stat -c %s "$MODEL") bytes"
if (( !quick )); then
  kv model_sha256 "$(sha256sum "$MODEL" | cut -d' ' -f1)"
fi
for so in liblayerpager.so libmadvise_shim.so libtoken_timer.so; do
  f="$ROOT/build/$so"
  if [[ -e "$f" ]]; then
    kv "$so" "built $(date -r "$f" -Is), sha256 $(sha256sum "$f" | cut -c1-16)"
  else
    kv "$so" "not built"
  fi
done
