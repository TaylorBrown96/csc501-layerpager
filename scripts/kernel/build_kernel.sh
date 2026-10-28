#!/usr/bin/env bash
# Class guide Step 6: compile the kernel. Starts itself inside a screen
# session named "build" so a dropped SSH connection doesn't kill make.
# The first build can take a few hours; later ones are incremental.
# Set NO_SCREEN=1 to run in the current terminal instead.
set -euo pipefail
source "$(dirname "$0")/common.sh"
no_root
[[ -f "$KDIR/.config" ]] || { echo "No $KDIR/.config. Run scripts/kernel/get_kernel.sh first." >&2; exit 1; }
log="$HOME/build.log"

if [[ -z "${STY:-}" && "${NO_SCREEN:-0}" != "1" ]]; then
  command -v screen >/dev/null || { echo "screen is not installed (run scripts/env/setup_vm.sh)" >&2; exit 1; }
  if screen -ls | grep -q '[.]build[[:space:]]'; then
    echo "A screen session named 'build' already exists. Attach with: screen -r build" >&2
    exit 1
  fi
  self="$(readlink -f "$0")"
  screen -dmS build bash -c "'$self'; echo; echo 'Press Enter to close this screen session.'; read"
  echo "Build started in screen session 'build'. Full log: $log"
  echo "  watch it:  screen -r build    (detach again with Ctrl-a then d)"
  echo "  or:        tail -f $log"
  exit 0
fi

cd "$KDIR"
start=$(date +%s)
set +e
make -j"$(nproc)" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
set -e
mins=$(( ($(date +%s) - start) / 60 ))

if [[ $status -eq 0 && -f arch/x86/boot/bzImage ]]; then
  echo
  echo "BUILD OK in ${mins} min: arch/x86/boot/bzImage is ready"
  echo "Next: scripts/kernel/install_kernel.sh"
else
  echo
  echo "BUILD FAILED after ${mins} min. First errors (the first one is the real one):"
  grep -n -i "error" "$log" | head
  exit 1
fi
