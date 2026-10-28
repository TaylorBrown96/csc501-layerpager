#!/usr/bin/env bash
# Quick check that the VM has what LayerPager needs.
echo "kernel:      $(uname -r)"
echo "cpus:        $(nproc)"
echo "memory:      $(free -h | awk '/Mem:/ {print $2 " total, " $7 " available"}')"
echo "swap:        $(free -h | awk '/Swap:/ {print $2}')"

if [[ "$(stat -fc %T /sys/fs/cgroup)" == "cgroup2fs" ]]; then
  echo "cgroup:      v2 [ok]"
  echo "controllers: $(cat /sys/fs/cgroup/cgroup.controllers)"
else
  echo "cgroup:      NOT v2 (need cgroup v2 for memory.max)"
fi

uf="/proc/sys/vm/unprivileged_userfaultfd"
[[ -r $uf ]] && echo "unpriv uffd: $(cat $uf)  (0 is fine: we use UFFD_USER_MODE_ONLY)"
[[ -e /dev/userfaultfd ]] && echo "/dev/userfaultfd: present" || echo "/dev/userfaultfd: missing"

command -v systemd-run >/dev/null && echo "systemd-run: [ok]" || echo "systemd-run: missing"
command -v cmake       >/dev/null && echo "cmake:       [ok]" || echo "cmake:       missing (sudo apt install cmake)"
command -v gcc         >/dev/null && echo "gcc:         $(gcc -dumpversion)" || echo "gcc:         missing"
[[ -x /usr/bin/time ]] && echo "/usr/bin/time: [ok]" || echo "/usr/bin/time: missing (sudo apt install time)"
command -v perf        >/dev/null && echo "perf:        [ok]" || echo "perf:        missing (optional)"
