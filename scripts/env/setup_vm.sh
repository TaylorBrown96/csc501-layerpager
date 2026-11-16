#!/usr/bin/env bash
# Install everything LayerPager needs on the VCL VM (Ubuntu 24.04).
# Includes the kernel build toolchain from the class guide (Step 2).
set -euo pipefail
[[ $EUID -ne 0 ]] || { echo "Run as your normal user; the script uses sudo where needed." >&2; exit 1; }

sudo apt-get update
sudo apt-get install -y \
  build-essential cmake git curl wget python3 python3-matplotlib \
  screen time fio \
  bison flex libncurses-dev libssl-dev libelf-dev libdw-dev dwarves zstd

# perf is optional and only packaged for distro kernels, so don't fail without it.
if ! sudo apt-get install -y linux-tools-common "linux-tools-$(uname -r)" 2>/dev/null; then
  echo "note: linux-tools for $(uname -r) not available, skipping perf"
fi

echo
echo "Disk space (a kernel build needs about 30 GB free):"
df -h / | tail -1
echo
echo "Done. Next: scripts/env/check_env.sh"
