#!/usr/bin/env bash
# Class guide Steps 3 and 4: download Linux 6.8 into ~/linux-6.8, configure it
# from the config the VM already boots, then apply our patch from the repo.
#
# Re-running is safe. Set FORCE_CONFIG=1 to redo the .config step.
set -euo pipefail
source "$(dirname "$0")/common.sh"
no_root

tarball="$HOME/linux-$KVER.tar.xz"
if [[ -d "$KDIR" ]]; then
  echo "$KDIR already exists, skipping download"
else
  [[ -f "$tarball" ]] || wget -O "$tarball" "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-$KVER.tar.xz"
  echo "Extracting (about a minute)"
  tar -C "$HOME" -xf "$tarball"
fi
cd "$KDIR"

# One-time git snapshot of the clean source, so save_patch.sh can export only
# the lines we changed. The kernel's own .gitignore keeps build output out.
if [[ ! -d .git ]]; then
  echo "Taking a git snapshot of the clean source (one time, a few minutes)"
  git init -q
  git add -A
  git -c user.name=csc501 -c user.email=csc501@localhost commit -q -m "linux-$KVER clean"
fi

if [[ ! -f .config || "${FORCE_CONFIG:-0}" == "1" ]]; then
  base="${BASE_CONFIG:-/boot/config-$(uname -r)}"
  [[ -f "$base" ]] || { echo "Can't find $base. Set BASE_CONFIG=/boot/config-<version>" >&2; exit 1; }
  echo "Starting from $base"
  cp "$base" .config
  make olddefconfig
  scripts/config --disable SYSTEM_TRUSTED_KEYS
  scripts/config --disable SYSTEM_REVOCATION_KEYS
  scripts/config --disable DEBUG_INFO
  scripts/config --set-str LOCALVERSION "$KLOCAL"
  make olddefconfig
else
  echo ".config already exists, keeping it (FORCE_CONFIG=1 to redo)"
fi

if [[ -f "$PATCH_FILE" ]]; then
  if git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "Our patch is already applied"
  elif git apply --check "$PATCH_FILE"; then
    git apply "$PATCH_FILE"
    echo "Applied kernel/patches/$(basename "$PATCH_FILE")"
  else
    echo "Could not apply $PATCH_FILE cleanly. Check 'git -C $KDIR status'." >&2
    exit 1
  fi
fi

echo
echo "Source ready in $KDIR (release will be $(make -s kernelrelease))"
echo "Edit files there, then run scripts/kernel/build_kernel.sh"
