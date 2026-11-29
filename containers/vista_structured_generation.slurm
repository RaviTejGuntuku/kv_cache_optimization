#!/usr/bin/env bash
#SBATCH -J structured-generation
#SBATCH -p gh-dev
#SBATCH -N 2
#SBATCH -n 2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:30:00
#SBATCH -o structured-generation-%j.out
#SBATCH -e structured-generation-%j.err

set -euo pipefail
export PHASE="${PHASE:-pilot}"
[[ "$PHASE" == pilot || "$PHASE" == full ]] || exit 1
[[ "$SLURM_NNODES" == 2 ]] || { echo 'Requires exactly two nodes'; exit 1; }
export MODEL_IDS=Qwen/Qwen3-8B
export RUN_NAME="${RUN_NAME:-$(date -u +%Y%m%dT%H%M%SZ)__structured_generation_headroom_${PHASE}}"
cd "$SCRATCH/kv_cache_research"
echo "STAGE starting job=$SLURM_JOB_ID nodes=$SLURM_NNODES phase=$PHASE run=$RUN_NAME modes=unconstrained,xgrammar,llguidance"
exec bash scripts/execute_structured_generation_vista.sh
