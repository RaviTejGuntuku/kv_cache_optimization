#!/usr/bin/env bash
#SBATCH -J kv-headroom
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -euo pipefail

IMAGE="${IMAGE:-$SCRATCH/containers/kv-cache-research_vista-cu128.sif}"
REPO_ROOT="${REPO_ROOT:-$SCRATCH/kv_cache_research}"
WORKSPACE_IN_CONTAINER="${WORKSPACE_IN_CONTAINER:-/workspace}"

SYSTEM="${SYSTEM:-vllm_apc}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
BUNDLE_ROOT="${BUNDLE_ROOT:-datasets/processed/empirical_headroom/shared_prefix_64x16}"
REQUEST_LIMIT="${REQUEST_LIMIT:-16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.7}"

module load tacc-apptainer

mkdir -p "$REPO_ROOT/experiments/results/slurm" "$SCRATCH/hf_home"
cd "$REPO_ROOT"

apptainer exec --nv \
  --bind "$REPO_ROOT:$WORKSPACE_IN_CONTAINER" \
  --bind "$SCRATCH:/scratch" \
  --env PYTHONPATH="$WORKSPACE_IN_CONTAINER" \
  --env HF_HOME="/scratch/hf_home" \
  --env TRANSFORMERS_CACHE="/scratch/hf_home/transformers" \
  --env HF_DATASETS_CACHE="/scratch/hf_home/datasets" \
  "$IMAGE" \
  bash -lc "cd $WORKSPACE_IN_CONTAINER && SYSTEM='$SYSTEM' MODEL='$MODEL' BUNDLE_ROOT='$BUNDLE_ROOT' REQUEST_LIMIT='$REQUEST_LIMIT' MAX_MODEL_LEN='$MAX_MODEL_LEN' GPU_MEMORY_UTILIZATION='$GPU_MEMORY_UTILIZATION' SKIP_VENV_ACTIVATE=1 benchmarking/setup/run_empirical_headroom_pilot.sh"
