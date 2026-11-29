#!/usr/bin/env bash
#SBATCH -J headroom-unlimited-pilot
#SBATCH -A CCR26042
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 01:00:00
set -euo pipefail
export RUN_NAME="${RUN_NAME:-$(date -u +%Y%m%dT%H%M%SZ)__headroom_unlimited_vista_pilot}"
cd "$SCRATCH/kv_cache_research"
printf 'STAGE start job=%s nodes=%s run=%s phase=ARM_build_then_synthetic_smoke_then_one_case\n' "$SLURM_JOB_ID" "$SLURM_NNODES" "$RUN_NAME"
srun --label --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --cpus-per-task=8 \
  bash scripts/execute_headroom_unlimited_vista.sh
