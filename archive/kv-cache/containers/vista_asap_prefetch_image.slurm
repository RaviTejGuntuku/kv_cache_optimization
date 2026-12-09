#!/usr/bin/env bash
#SBATCH -J asap-prefetch-image
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gg
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH --mail-user=rg48264@my.utexas.edu
#SBATCH --mail-type=END,FAIL

set -Eeuo pipefail
trap 'status=$?; printf "Image publication failed (exit=%s line=%s command=%s)\n" "$status" "$LINENO" "$BASH_COMMAND" >&2' ERR

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$REPO_ROOT" || ! -r "$REPO_ROOT/scripts/prepare_vista_asap_prefetch_runtime.sh" ]]; then
  echo "Could not locate the synced repository from SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}" >&2
  exit 1
fi

source "$REPO_ROOT/scripts/prepare_vista_asap_prefetch_runtime.sh"

image_name="$(basename "$IMAGE")"
sidecar="${IMAGE}.sha256"
sidecar_tmp="${sidecar}.partial.${SLURM_JOB_ID}"
digest="$(sha256sum "$IMAGE" | awk '{print $1}')"
printf '%s  %s\n' "$digest" "$image_name" > "$sidecar_tmp"
mv "$sidecar_tmp" "$sidecar"

printf 'Published image: %s\n' "$IMAGE"
printf 'Published checksum: %s\n' "$sidecar"
