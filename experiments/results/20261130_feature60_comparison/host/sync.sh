#!/bin/bash
set -euo pipefail
cd /Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research
ROOT=experiments/results/20261130_feature60_comparison
mkdir -p "$ROOT/pod-a" "$ROOT/pod-b"
rsync -az --exclude source --exclude '*.tar.gz' --exclude '.pending-*' -e 'ssh -p 25952' root@160.250.71.214:/workspace/feature60/ "$ROOT/pod-a/" &
FIRST=$!
rsync -az --exclude source --exclude '*.tar.gz' --exclude '.pending-*' -e 'ssh -p 34785' root@195.26.232.134:/workspace/feature60/ "$ROOT/pod-b/" &
SECOND=$!
wait "$FIRST"
wait "$SECOND"
python3 -m experiments.analysis.feature60_report
