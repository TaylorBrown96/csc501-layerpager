#!/usr/bin/env bash
# Save every change we've made to ~/linux-6.8 (compared to the clean source)
# into kernel/patches/csc501.patch, so it can be committed and the other
# person can rebuild the same kernel with get_kernel.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$KDIR"
[[ -d .git ]] || { echo "No git snapshot in $KDIR. Run scripts/kernel/get_kernel.sh first." >&2; exit 1; }

git add -A -N .     # include new files we created, without staging content
trap 'git reset -q' EXIT   # undo the temporary index change when done
if git diff --quiet HEAD; then
  echo "No changes in $KDIR compared to the clean source."
  exit 0
fi
mkdir -p "$(dirname "$PATCH_FILE")"
git diff --binary HEAD > "$PATCH_FILE"
git diff --stat HEAD
echo
echo "Saved to kernel/patches/$(basename "$PATCH_FILE"). Commit it to the repo."
