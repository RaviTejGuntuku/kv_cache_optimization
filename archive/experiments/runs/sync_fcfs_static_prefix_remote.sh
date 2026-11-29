#!/bin/zsh
set -euo pipefail

ROOT="/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research"
LOG_FILE="$ROOT/runs/logs/fcfs_static_prefix_sync.out"
DEST="$ROOT/results/remote_sync/fcfs_static_prefix"

mkdir -p "$ROOT/runs/logs" "$DEST"

while true; do
  rsync -az \
    -e "ssh -p 18909 -i ~/.ssh/id_ed25519" \
    --include "*/" \
    --include "run_metadata.json" \
    --include "benchmarks/*.jsonl" \
    --include "traces/*.jsonl" \
    --include "plans/*.json" \
    --exclude "*" \
    root@103.207.149.52:/workspace/kv_cache_research/runs/experiments/fcfs_static_prefix/ \
    "$DEST/" >> "$LOG_FILE" 2>&1
  sleep 120
done
