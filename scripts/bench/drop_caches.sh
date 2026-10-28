#!/usr/bin/env bash
# Flush dirty pages and drop the page cache so every run starts cold.
set -euo pipefail
sync
echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
echo "page cache dropped"
