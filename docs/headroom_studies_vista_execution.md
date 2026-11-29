# Running the Headroom Studies on Vista

The repository now contains measurement entry points, not a GPU provisioning system. The user remains responsible for building the container, copying or publishing it to Vista, obtaining a Vista GH allocation, and starting every GPU run.

Agents must not invoke the obsolete RunPod launcher or submit Vista jobs.

## Responsibilities

### Local host, before Vista

1. Build the container image containing this repository and its pinned vLLM/LMCache environment.
2. Publish or copy that image to Vista.
3. Commit and push the exact repository revision that the image contains.

### Vista login node

1. Pull the chosen repository revision and image.
2. Manually request or submit a Vista GH GPU job.
3. Do not run the measurements on the login node.

### Already allocated Vista GH node

Enter the container with NVIDIA support and mount this repository at `/workspace`. The exact image and allocation commands are intentionally left to the user because they are site- and account-specific.

Inside the allocated container, first run the pilot:

```bash
cd /workspace
MODE=pilot \
STUDY=both \
OUTPUT_BASE=/scratch/<vista-user>/headroom_results \
RUN_ID=<pilot-run-id> \
bash scripts/execute_headroom_studies_on_allocated_vista.sh
```

The default pilot is deliberately small: Headroom 1 uses batches 1 and 4,
three turns, and two measured repetitions; Headroom 2 uses three compute
samples, two DMA repetitions, and `K={1,1024,32768}` in both directions. It
also retains one Nsight trace per direction. Reserve 45 minutes; the expected
runtime with a warm model cache is 10-30 minutes.

The script refuses to run unless `SLURM_JOB_ID` is present. It does not allocate hardware, submit a job, build an image, or create an instance.

The pilot performs:

- the production-shape Headroom 1 capacity probe;
- small end-to-end LMCache and HBM-oracle measurements;
- the Headroom 2 compute and DMA pilot; and
- one Nsight Systems trace for H2D and one for D2H at `K=1024`.

Do not start the full measurement until both pilot validation files pass, the traces visibly show copy/model overlap, and the pilot artifacts can be pulled and plotted locally.

The complete pilot and full-run pass/fail contract is listed in
`docs/headroom_study_invariants.md`.

If the capacity probe fails at the default `BASE_UNIT=256`, choose a smaller multiple of 16 and use it consistently for both studies. Rerun the pilot with that value:

```bash
BASE_UNIT=<fitting-multiple-of-16> MODE=pilot STUDY=both \
OUTPUT_BASE=/scratch/<vista-user>/headroom_results RUN_ID=<pilot-run-id> \
bash scripts/execute_headroom_studies_on_allocated_vista.sh
```

Then run the full job manually in a fresh result directory:

```bash
BASE_UNIT=<validated-base-unit> MODE=full STUDY=both \
OUTPUT_BASE=/scratch/<vista-user>/headroom_results RUN_ID=<full-run-id> \
bash scripts/execute_headroom_studies_on_allocated_vista.sh
```

The intended combined GPU measurement budget is 4-7 hours. This is not guaranteed statically: use the pilot's observed wall time to size the Vista allocation before launching the full job. Model download, image setup, queueing, and local plotting are outside that measurement budget.

## Pull and plot on the local host

The GPU writes raw measurements, manifests, invariance checks, summaries, traces, and checksums. It does not generate graphs.

The local Python environment needs Matplotlib for graph generation. Install it in the local project environment if it is not already available.

Pull each completed study directory separately from the local repository checkout:

```bash
bash scripts/pull_and_analyze_headroom_results.sh \
  <vista-user> 1 /scratch/<vista-user>/headroom_results/<run-id>__headroom_1_<pilot-or-full>

bash scripts/pull_and_analyze_headroom_results.sh \
  <vista-user> 2 /scratch/<vista-user>/headroom_results/<run-id>__headroom_2_<pilot-or-full>
```

The pull command verifies the GPU-generated inventory and checksums before generating graphs locally. The authoritative result is the resulting directory under `experiments/results/`; keep the Vista staging copy until local verification succeeds.

## Static checks before building the image

These checks do not require a GPU:

```bash
python3 -m unittest discover -s benchmarking/headroom_studies -p 'test_*.py'
python3 -m unittest \
  benchmarking.runners.test_run_headroom_1 \
  benchmarking.runners.test_run_headroom_2 \
  benchmarking.runners.test_probe_headroom_1_capacity \
  benchmarking.analysis_scripts.test_analyze_headroom_1 \
  benchmarking.analysis_scripts.test_analyze_headroom_2 \
  benchmarking.setup.test_finalize_headroom_results \
  benchmarking.headroom_empirical.test_reuse_invariants
bash -n scripts/execute_headroom_studies_on_allocated_vista.sh
bash -n scripts/pull_and_analyze_headroom_results.sh
```

The container startup check, `benchmarking/setup/check_headroom_runtime_contract.py`, additionally verifies the pinned vLLM API, CUDA-enabled PyTorch, LMCache import, Qwen attention hook point, and timestamp patch before any measurement begins.
