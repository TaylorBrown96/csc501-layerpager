# Kernel patches

`csc501.patch` holds every change we've made to the Linux 6.8 source,
compared to the clean kernel.org tarball. The kernel source itself is never
committed (it's over 1 GB).

- Save your changes:   `scripts/kernel/save_patch.sh`
- Rebuild from them:   `scripts/kernel/get_kernel.sh` (downloads 6.8 and applies the patch),
                       then `build_kernel.sh` and `install_kernel.sh`

Only needed for the stretch goal (tracing in the page fault path). The main
experiments run on the stock 6.8.0-124-generic kernel.
