#!/usr/bin/env bash
#SBATCH -J h2-extension
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -euo pipefail

IMAGE="${IMAGE:-$SCRATCH/containers/kv-cache-research_vista-cu128.sif}"
REPO_ROOT="${REPO_ROOT:-$SCRATCH/kv_cache_research}"
MODE="${MODE:-pilot}"

set +u
module load tacc-apptainer
set -u
mkdir -p "$SCRATCH/hf_home" "$SCRATCH/headroom_results"
cd "$REPO_ROOT"

apptainer exec --nv \
  --bind "$REPO_ROOT:/workspace" \
  --bind "$SCRATCH:/scratch" \
  --env PYTHONPATH=/workspace \
  --env HF_HOME=/scratch/hf_home \
  --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
  --env HF_DATASETS_CACHE=/scratch/hf_home/datasets \
  "$IMAGE" \
  bash -lc "cd /workspace && MODE='$MODE' WORKSPACE_ROOT=/workspace OUTPUT_BASE=/scratch/headroom_results bash scripts/execute_headroom_2_extension_on_allocated_vista.sh"
