# Shared settings for the kernel scripts. Sourced, not run.
KVER="${KVER:-6.8}"
KDIR="${KDIR:-$HOME/linux-$KVER}"
KLOCAL="${KLOCAL:--csc501}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PATCH_FILE="$REPO_ROOT/kernel/patches/csc501.patch"

no_root() {
  if [[ $EUID -eq 0 ]]; then
    echo "Don't run this with sudo. It asks for sudo only where it needs it," >&2
    echo "and root-owned build files break later builds." >&2
    exit 1
  fi
}
