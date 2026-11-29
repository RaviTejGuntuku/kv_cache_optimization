#!/usr/bin/env bash
#SBATCH -J headroom-unlimited-case
#SBATCH -A CCR26042
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH -t 02:00:00
set -euo pipefail
: "${MODEL:?Set the selected model}" "${TASK:?Set the selected task}"
export MODE=full
export RUN_NAME="$(date -u +%Y%m%dT%H%M%SZ)__headroom_unlimited_vista_full_${SLURM_JOB_ID}"
cd "$SCRATCH/kv_cache_research"
srun --label --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --cpus-per-task=8 \
  bash scripts/execute_headroom_unlimited_vista.sh
