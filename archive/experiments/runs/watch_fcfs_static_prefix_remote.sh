#!/bin/zsh
set -euo pipefail

ROOT="/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research"
LOG_FILE="$ROOT/runs/logs/fcfs_static_prefix_monitor.out"

mkdir -p "$ROOT/runs/logs"

while true; do
  ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  {
    echo "[$ts] polling remote"
    ssh -p 18909 -i ~/.ssh/id_ed25519 root@103.207.149.52 \
      "ps -ef | egrep 'run_two_pass_benchmark|sglang.launch_server|bench_serving' | grep -v grep || true"
    echo
    echo "LOGTAIL"
    ssh -p 18909 -i ~/.ssh/id_ed25519 root@103.207.149.52 \
      "tail -n 25 /workspace/kv_cache_research/runs/logs/fcfs_static_prefix_gpu_20260419.log 2>/dev/null || true"
    echo
    echo "DONE_DIRS"
    ssh -p 18909 -i ~/.ssh/id_ed25519 root@103.207.149.52 \
      "find /workspace/kv_cache_research/runs/experiments/fcfs_static_prefix -maxdepth 4 -type f \\( -path '*/benchmarks/lru.jsonl' -o -path '*/benchmarks/belady.jsonl' -o -path '*/traces/lru.jsonl' -o -path '*/traces/belady.jsonl' -o -path '*/plans/belady_plan.json' -o -name run_metadata.json \\) | sort"
    echo
  } >> "$LOG_FILE" 2>&1
  sleep 90
done
