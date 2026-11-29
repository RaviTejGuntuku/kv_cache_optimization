#!/usr/bin/env bash
#SBATCH -J jit-prefetch-pilot
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh-dev
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH --mail-user=rg48264@my.utexas.edu
#SBATCH --mail-type=END,FAIL

set -Eeuo pipefail
trap 'status=$?; printf "JIT pilot failed (exit=%s line=%s command=%s)\n" "$status" "$LINENO" "$BASH_COMMAND" >&2' ERR

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$REPO_ROOT" || ! -r "$REPO_ROOT/scripts/prepare_vista_asap_prefetch_runtime.sh" ]]; then
  echo "Could not locate the synced repository." >&2
  exit 1
fi
export REQUIRE_IMAGE_SHA256=1
source "$REPO_ROOT/scripts/prepare_vista_asap_prefetch_runtime.sh"

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
"$APPTAINER_BIN" exec --nv \
  --bind "$REPO_ROOT:/workspace" \
  --bind "$SCRATCH:/scratch" \
  --env SCRATCH=/scratch \
  --env OUTPUT_BASE=/scratch/headroom_results \
  --env HF_HOME=/scratch/hf_home \
  --env HF_HUB_CACHE=/scratch/hf_home/hub \
  --env XDG_CACHE_HOME=/scratch/hf_home/xdg \
  --env PYTHONPATH=/workspace:/opt/sglang/python \
  --env MODE=pilot \
  --env MAX_MEASUREMENT_SECONDS=3000 \
  --env RUN_ID="$RUN_ID" \
  --env PIPELINE_RUN_SPEC="${PIPELINE_RUN_SPEC:-}" \
  --env SLURM_JOB_ID="$SLURM_JOB_ID" \
  "$IMAGE" \
  bash -lc 'source /opt/asap-venv/bin/activate && cd /workspace && bash scripts/execute_jit_prefetch_study_on_allocated_vista.sh'
