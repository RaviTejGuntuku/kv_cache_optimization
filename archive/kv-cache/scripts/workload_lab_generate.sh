#!/usr/bin/env bash
set -euo pipefail

# Shell-script wrapper for reproducible workload-lab runs.
# Override criteria with environment variables, or pass extra CLI flags at the end.

MODE="${MODE:-synthetic}"
WORKLOAD_ID="${WORKLOAD_ID:-workload_lab_shell}"
OUTPUT_ROOT="${OUTPUT_ROOT:-generated/workload_lab/${WORKLOAD_ID}}"
DB="${DB:-generated/workload_lab/runs.sqlite}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PAGE_TOKENS="${PAGE_TOKENS:-256}"
REQUEST_COUNT="${REQUEST_COUNT:-64}"
TENANTS="${TENANTS:-4}"
ARRIVAL_RATE="${ARRIVAL_RATE:-8}"
CONCURRENCY="${CONCURRENCY:-8}"
HBM_GIB="${HBM_GIB:-24}"
DRAM_GIB="${DRAM_GIB:-128}"
SSD_GIB="${SSD_GIB:-512}"
HBM_KV_FRACTION="${HBM_KV_FRACTION:-0.70}"
DRAM_KV_FRACTION="${DRAM_KV_FRACTION:-0.60}"
SSD_KV_FRACTION="${SSD_KV_FRACTION:-0.50}"
TARGET_REUSE_DISTANCE_PAGES="${TARGET_REUSE_DISTANCE_PAGES:-}"
MAX_REUSE_DISTANCE_PAGES="${MAX_REUSE_DISTANCE_PAGES:-}"
OBJECT_PAGES="${OBJECT_PAGES:-4}"
OBJECTS_PER_REQUEST="${OBJECTS_PER_REQUEST:-3}"
UNIQUE_PAGES_PER_REQUEST="${UNIQUE_PAGES_PER_REQUEST:-1}"
POLICIES="${POLICIES:-OPT,LRU,FIFO,RRIP}"

common=(
  --db "$DB"
  --output-root "$OUTPUT_ROOT"
  --workload-id "$WORKLOAD_ID"
  --model "$MODEL"
  --page-tokens "$PAGE_TOKENS"
  --request-count "$REQUEST_COUNT"
  --tenants "$TENANTS"
  --arrival-rate "$ARRIVAL_RATE"
  --concurrency "$CONCURRENCY"
  --hbm-gib "$HBM_GIB"
  --dram-gib "$DRAM_GIB"
  --ssd-gib "$SSD_GIB"
  --hbm-kv-fraction "$HBM_KV_FRACTION"
  --dram-kv-fraction "$DRAM_KV_FRACTION"
  --ssd-kv-fraction "$SSD_KV_FRACTION"
  --object-pages "$OBJECT_PAGES"
  --objects-per-request "$OBJECTS_PER_REQUEST"
  --unique-pages-per-request "$UNIQUE_PAGES_PER_REQUEST"
  --policies "$POLICIES"
)

if [[ -n "$TARGET_REUSE_DISTANCE_PAGES" ]]; then
  common+=(--target-reuse-distance-pages "$TARGET_REUSE_DISTANCE_PAGES")
fi
if [[ -n "$MAX_REUSE_DISTANCE_PAGES" ]]; then
  common+=(--max-reuse-distance-pages "$MAX_REUSE_DISTANCE_PAGES")
fi

case "$MODE" in
  synthetic)
    python3 -m benchmarking.workload_lab.cli generate-synthetic "${common[@]}" "$@"
    ;;
  trace)
    : "${SOURCE_TRACE:?SOURCE_TRACE is required when MODE=trace}"
    python3 -m benchmarking.workload_lab.cli sample-trace --source "$SOURCE_TRACE" "${common[@]}" "$@"
    ;;
  empirical)
    : "${BUNDLE_ROOT:?BUNDLE_ROOT is required when MODE=empirical}"
    python3 -m benchmarking.workload_lab.cli import-empirical --bundle-root "$BUNDLE_ROOT" "${common[@]}" "$@"
    ;;
  *)
    echo "Unsupported MODE=$MODE. Use synthetic, trace, or empirical." >&2
    exit 2
    ;;
esac
