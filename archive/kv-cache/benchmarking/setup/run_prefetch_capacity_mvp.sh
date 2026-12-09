#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv-mvp}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/experiments/results/20260715_prefetch_capacity_mvp}"
NSYS_BIN="${NSYS_BIN:-/opt/nvidia/nsight-compute/2025.1.1/host/target-linux-x64/nsys}"

systems=(lmcache_exact lmcache_cacheblend)
workloads=(
  prefetch_bandwidth_demand_ladder_v1
  prefetch_queue_hbm_pressure_steady_v1
  prefetch_queue_hbm_pressure_bursty_v1
  prefetch_queue_hbm_dram_pressure_steady_v1
  prefetch_queue_hbm_dram_pressure_bursty_v1
)
reports=(
  cuda_gpu_mem_time_sum
  cuda_gpu_mem_size_sum
  cuda_api_sum
  cuda_gpu_kern_sum
  nvtx_gpu_proj_trace
  osrt_sum
)

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "Missing benchmark environment: $VENV_DIR" >&2
  exit 2
fi
if [[ ! -x "$NSYS_BIN" ]]; then
  echo "Missing Nsight Systems CLI: $NSYS_BIN" >&2
  exit 2
fi

cd "$ROOT_DIR"
"$VENV_DIR/bin/python" benchmarking/setup/patch_vllm_for_lmcache_cacheblend.py
"$VENV_DIR/bin/python" benchmarking/setup/patch_vllm_queue_metrics.py
"$VENV_DIR/bin/python" -c '
import transformers
import lmcache.c_ops as c_ops
assert transformers.__version__ == "4.57.1", transformers.__version__
assert hasattr(c_ops, "multi_layer_kv_transfer")
print("Environment gate passed: transformers=4.57.1, lmcache.c_ops=native")
'

for system in "${systems[@]}"; do
  for workload in "${workloads[@]}"; do
    if [[ "${ONLY_QUEUE:-0}" == "1" && "$workload" == "prefetch_bandwidth_demand_ladder_v1" ]]; then
      continue
    fi
    run_root="$OUTPUT_ROOT/$system/$workload"
    workload_root="$ROOT_DIR/generated/workload_lab/$workload"
    mkdir -p "$run_root"
    if [[ "${SKIP_COMPLETE:-0}" == "1" ]] && "$VENV_DIR/bin/python" - \
      "$run_root" "$workload_root" "$system" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

run_root = Path(sys.argv[1])
workload_root = Path(sys.argv[2])
system = sys.argv[3]
summary_path = run_root / "summary.json"
run_manifest_path = run_root / "run_manifest.json"
profile_path = run_root / "profile.nsys-rep"
if not (summary_path.is_file() and run_manifest_path.is_file() and profile_path.is_file()):
    raise SystemExit(1)
summary = json.loads(summary_path.read_text())
run_manifest = json.loads(run_manifest_path.read_text())
workload_manifest = json.loads((workload_root / "manifest.json").read_text())
workload_manifest_sha256 = hashlib.sha256(
    (workload_root / "manifest.json").read_bytes()
).hexdigest()
tiers = {tier["name"]: tier["kv_bytes"] for tier in workload_manifest["tiers"]}
valid = (
    summary.get("queue_timestamp_coverage") == 1.0
    and run_manifest.get("system") == system
    and run_manifest.get("request_count") == workload_manifest["num_requests"]
    and run_manifest.get("workload_manifest_sha256") == workload_manifest_sha256
    and run_manifest.get("hbm_kv_bytes") == tiers["HBM"]
    and run_manifest.get("dram_kv_bytes") == tiers["DRAM"]
    and run_manifest.get("ssd_kv_bytes") == tiers["SSD"]
)
raise SystemExit(0 if valid else 1)
PY
    then
      echo "[$(date -u +%FT%TZ)] skip-complete system=$system workload=$workload"
      continue
    fi
    echo "[$(date -u +%FT%TZ)] system=$system workload=$workload"
    "$NSYS_BIN" profile \
      --trace=cuda,nvtx,osrt \
      --sample=none \
      --cpuctxsw=none \
      --trace-fork-before-exec=true \
      --cuda-memory-usage=true \
      --force-overwrite=true \
      --output="$run_root/profile" \
      "$VENV_DIR/bin/python" benchmarking/runners/run_online_prefetch_workload.py \
        --system "$system" \
        --workload-root "$workload_root" \
        --output-root "$run_root" \
      >"$run_root/run.log" 2>&1

    for report in "${reports[@]}"; do
      "$NSYS_BIN" stats \
        --force-export=true \
        --force-overwrite=true \
        --report "$report" \
        --format csv \
        --output "$run_root/stats" \
        "$run_root/profile.nsys-rep" \
        >"$run_root/stats_${report}.log" 2>&1 || true
    done
    "$VENV_DIR/bin/python" -c \
      'import json,sys; assert json.load(open(sys.argv[1]))["queue_timestamp_coverage"] == 1.0' \
      "$run_root/summary.json"
  done
done

echo "Completed prefetch capacity MVP: $OUTPUT_ROOT"
