#!/usr/bin/env bash
# Class guide "Undoing all of it": remove the custom kernel from /boot and
# /lib/modules. Boot the stock kernel first. ~/linux-6.8 is left alone.
set -euo pipefail
source "$(dirname "$0")/common.sh"
no_root
krel="${KREL:-}"
if [[ -z "$krel" && -d "$KDIR" ]]; then krel="$(make -s -C "$KDIR" kernelrelease)"; fi
krel="${krel:-6.8.0$KLOCAL}"

if [[ "$(uname -r)" == "$krel" ]]; then
  echo "You're running $krel right now. Reboot into 6.8.0-124-generic first" >&2
  echo "(GRUB menu > Advanced options for Ubuntu)." >&2
  exit 1
fi
read -r -p "Remove kernel $krel from /boot and /lib/modules? [y/N] " ans || ans=""
[[ "$ans" == [yY] ]] || { echo "Cancelled"; exit 0; }
sudo rm -rf "/lib/modules/$krel"
sudo rm -f /boot/*"$krel"*
sudo update-grub
echo "Removed $krel."
