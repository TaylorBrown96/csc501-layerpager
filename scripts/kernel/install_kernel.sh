#!/usr/bin/env bash
# Class guide Step 7: free space in /boot, then install modules and the kernel.
# Never touches the stock 6.8.0-124-generic kernel.
set -euo pipefail
source "$(dirname "$0")/common.sh"
no_root
cd "$KDIR"
[[ -f arch/x86/boot/bzImage ]] || { echo "No bzImage yet. Run scripts/kernel/build_kernel.sh first." >&2; exit 1; }
krel="$(make -s kernelrelease)"
echo "Installing kernel $krel"

# Leftover initrd images named in the class guide. Neither is used by this VM.
for f in /boot/initrd.img-5.15.0-106-generic /boot/initrd.img-6.8.0-111-generic; do
  if [[ -f "$f" ]]; then
    read -r -p "Delete unused $f to free space in /boot? [y/N] " ans || ans=""
    if [[ "$ans" == [yY] ]]; then sudo rm "$f"; fi
  fi
done

df -h /boot | tail -1
avail_kb=$(df -Pk /boot | awk 'NR==2 {print $4}')
if (( avail_kb < 200 * 1024 )); then
  echo "Less than 200 MB free in /boot. The new initrd alone is 50 to 100 MB." >&2
  echo "Free some space first so the install doesn't stop halfway." >&2
  exit 1
fi

sudo make modules_install
sudo make install

missing=0
for f in config initrd.img vmlinuz; do
  if [[ -f "/boot/$f-$krel" ]]; then echo "  ok       /boot/$f-$krel"
  else echo "  MISSING  /boot/$f-$krel"; missing=1; fi
done
if (( missing )); then
  echo "Don't reboot yet: a file is missing (usually the initrd)." >&2
  exit 1
fi
sudo grep -q "$krel" /boot/grub/grub.cfg || sudo update-grub

echo
echo "Installed. Reboot with: sudo reboot"
echo "Then check:  uname -r                 (should print $krel)"
echo "             sudo dmesg | grep CSC501"
