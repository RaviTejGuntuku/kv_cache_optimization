# Canonical Vista retrieval for ASAP prefetch runs

For the ASAP/SGLang study, do not use the generic headroom pull command or
manually create a destination directory. The canonical Mac-side command is:

```bash
cd /Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research

bash scripts/pull_and_analyze_asap_prefetch_results.sh \
  ravitejg \
  /scratch/11504/ravitejg/asap_prefetch_results/<run-directory>
```

`<run-directory>` is the exact basename printed by the Vista launcher, for
example:

```text
20260924T120000Z__asap_prefetch_pilot
```

The helper performs the entire retrieval gate:

1. `rsync`s the complete remote directory into
   `experiments/results/<run-directory>/` while preserving the basename.
2. Refuses to merge into an existing local result directory.
3. Runs `finalize_headroom_results.py --verify` using
   `.venv-analysis/bin/python`.
4. Runs `analyze_asap_prefetch_study.py` and writes graphs under the local
   `analysis/` directory.

The remote source path must be absolute and must not have a trailing slash.
Keep the Vista copy until local checksum verification succeeds. If the job
failed before finalization (for example during Apptainer image setup), there
may be no result directory; inspect the Slurm files in the submission
directory instead:

```bash
cat asap-prefetch-pilot-<job-id>.out
cat asap-prefetch-pilot-<job-id>.err
```

The older `pull_and_analyze_headroom_results.sh` helper is for Headroom 1/2,
not this ASAP prefetch study.

## Interactive Vista execution

The local `.venv-analysis` environment is for Mac-side verification and
analysis. It is not synced to Vista and must not be activated on a Vista GH
node. The ASAP study runtime is `/opt/asap-venv` inside the pinned Apptainer
image.

After obtaining an interactive `idev` allocation, run the host-side runtime
preparation script and then invoke the same container command as the Slurm
pilot wrapper:

```bash
cd "$SCRATCH/kv_cache_research"
source scripts/prepare_vista_asap_prefetch_runtime.sh

"$APPTAINER_BIN" exec --nv \
  --bind "$REPO_ROOT:/workspace" \
  --bind "$SCRATCH:/scratch" \
  --env SCRATCH=/scratch \
  --env OUTPUT_BASE=/scratch/asap_prefetch_results \
  --env HF_HOME=/scratch/hf_home \
  --env HF_HUB_CACHE=/scratch/hf_home/hub \
  --env XDG_CACHE_HOME=/scratch/hf_home/xdg \
  --env PYTHONPATH=/workspace:/opt/sglang/python \
  --env MODE=pilot \
  --env RUN_ID="dev-$(date -u +%Y%m%dT%H%M%SZ)" \
  --env SLURM_JOB_ID="$SLURM_JOB_ID" \
  "$IMAGE" \
  bash -lc 'source /opt/asap-venv/bin/activate && cd /workspace && bash scripts/execute_asap_prefetch_study_on_allocated_vista.sh'
```

Do not run `source .venv-analysis/bin/activate` on Vista for this study.
