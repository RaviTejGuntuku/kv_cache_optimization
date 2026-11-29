#!/usr/bin/env bash
#SBATCH -J headroom44-pilot
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 01:00:00
set -euo pipefail
export PHASE="${PHASE:-pilot}"
export RUN_NAME="${RUN_NAME:-$(date -u +%Y%m%dT%H%M%SZ)__structured_generation_headroom_${PHASE}}"
cd "$SCRATCH/kv_cache_research"
echo "STAGE start job=$SLURM_JOB_ID run=$RUN_NAME phase=$PHASE nodes=$SLURM_NNODES modes=unconstrained,xgrammar,llguidance"
exec bash scripts/execute_headroom44_vista.sh
