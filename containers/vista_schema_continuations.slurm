#!/usr/bin/env bash
#SBATCH -J schema-continue-pilot
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:30:00
set -euo pipefail
export PHASE="${PHASE:-pilot}"
export RUN_NAME="${RUN_NAME:-$(date -u +%Y%m%dT%H%M%SZ)__schema_continuations_${PHASE}}"
cd "$SCRATCH/kv_cache_research"
exec bash scripts/execute_continuations_vista.sh
