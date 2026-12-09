#!/usr/bin/env bash
# Dedicated, already-authorized demo pod only. Never provisions or stops a pod.
# Run on the GPU host from the deployed source directory.
set -euo pipefail
results="${1:?Absolute demo results directory required}"
port="${2:-8788}"
mkdir -p "$results"
exec 9>"$results/demo-supervisor.lock"
flock -n 9 || { echo 'Demo supervisor already running'; exit 1; }
child=''
trap 'trap - TERM INT; if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi; exit 0' TERM INT
while true; do
  output="$results/server-$(date -u +%Y%m%dT%H%M%SZ)-$RANDOM"
  printf 'Starting demo server with fresh evidence directory %s\n' "$output"
  bash scripts/run_schemamason_demo.sh "$output" "$port" &
  child=$!
  if wait "$child"; then code=0; else code=$?; fi
  child=''
  printf 'Demo server exited (%s); restarting in 15 seconds. Interrupted requests are not retried.\n' "$code"
  sleep 15 &
  child=$!
  wait "$child" || true
  child=''
done
