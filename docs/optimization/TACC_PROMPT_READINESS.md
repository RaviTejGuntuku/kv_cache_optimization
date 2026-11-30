# TACC prompt optimization readiness

Status: local tests and read-only remote inventory complete; no new allocation submitted and no remote environment changed.
The governing study is [EXPERIMENT.md](../../experiments/specs/prompt_optimization_tacc/EXPERIMENT.md).
Start with **one GH node, gh-dev, one hour**, Qwen3-8B BF16, hidden-schema questions,
real GEPA optimization with a 12-evaluation pilot budget. Size subsequent jobs
from the pilot; four-model throughput is not yet measured.

## What is already evidenced

| Component | Evidence | Remaining gate |
|---|---|---|
| Vista image | Prior November28 pilot used `kv-cache-research_vista-cu128.sif`, SHA256 `c923c4d510b04a4426f4f59b39862cbf2e10e9858c135547d3ba653c3d62f444` | Recheck current remote file; a familiar filename is insufficient |
| GPU/software | Prior runtime contract passed on NVIDIA GH200120GB: Torch2.9.0+cu128, CUDA12.8, Transformers4.57.1, llguidance1.9.1, jsonschema4.25.1; separate XGrammar0.2.8 check | Repeat contract inside new allocation |
| Native compiler/runtime | Prior scratch prefix provides ARM OCaml4.14.2, Dune, yojson/uutf/zarith/uri, C++20, CMake, nlohmann_json3.12; Node22 performs independent regex validation | Build current source in a fresh isolated ARM build directory; do not copy Mac executables |
| Ours reusable artifacts | `PreparedSchema` saves/loads tokenizer-linked plans; fresh runtime state per document | Exercise current optimized prompt interface with both artifact states |
| XGrammar reuse | Resident compiler cache; `CompiledGrammar.serialize_json`/`deserialize_json`; fresh matcher per document; one compilation thread | Confirm same-schema load/clone equivalence and account for startup separately |
| llguidance reuse | Prepared engine plus `matcher.deep_copy()` starts fresh state | No equivalent serialized compiled-artifact path in current harness: report disk artifact as unavailable, not zero-cost |
| Forced-span helpers | `implementation/forced_tokens.py`: XGrammar `find_jump_forward_string()` with byte/token checks and fork; llguidance `compute_ff_tokens()` with deep-copy checks | Helpers are not wired into resident generation yet; block comparative claims until integration |

Historical evidence lives under
`experiments/results/20261128T015905Z__headroom_unlimited_vista_pilot/`.
This demonstrates that the older environment worked, not that GEPA/NF4/the new
runner have passed a GPU pilot.

## Concrete blockers and checks

1. **SSH/MFA:** authenticated read-only checks now pass using the existing control socket. Remote image SHA matches the historical pin; ARM scratch toolchain READY and base overlay `7caf608cacdd` are present. Account `CCR26042` has `qdefault`; prior job1176025 used it.
2. **GEPA:** pin0.1.4 and its dependencies in the new optimizer requirements.
   The new `requirements-optimizer.txt` pins GEPA0.1.4; existing `requirements-smoke.txt` does not include it. Use a separate hashed
   scratch overlay and verify versions; no global package upgrades or image build.
3. **NF4 on ARM/GH:** bitsandbytes is absent from the existing requirements.
   Nemo is not present in the inspected remote model cache. Actual Mistral-Nemo NF4 load/forward and chat-template/context checks are still
   needed. Existing BF16 Qwen runs do not establish this. No silent BF16 substitute.
4. **Real jump-forward:** current `resident_experiment.evaluate` wraps the matcher
   in `MeasuredMask`; `unlimited_session.generate` only masks, samples, accepts and
   forwards one sampled token. Merely having the helper API does not enable it.
   Integrate forced-span proposals, commit tokens, prefill them into the same KV,
   record inserted tokens and separate prefill timing. Do not invent removed mass
   for steps that bypass logits. CPU helper tests passed7/7 in this audit.
5. **Frozen input/scoring:** verify the optimizer split excludes the fixed12 from
   training and preserves task families. New feature60 semantic scorer adapters
   must pass before StageB. Never treat source-review prose as an executable scorer.
6. **Sync:** the skill's older `benchmarking/setup/sync_to_vista.sh` is missing in
   the current checkout. Use explicit scoped sync (no `--delete`, no local results,
   no native Mac builds), and record the exact transferred source hashes.
7. **Full context:** tokenize actual rendered prompts with the actual model.
   Preserve full source and previous answers; reserve answer space and classify
   genuine context exhaustion separately. A template character cap is not proof.

## Launcher contract

The new launcher only executes inside an already authorized single-node Vista
allocation. It never submits Slurm jobs or builds a container image. It verifies
image identity, Python pins, current ARM native binaries and the source inventory;
then calls:

```text
python -m implementation.prompt_optimization_tacc
  --output /scratch/headroom_results/RUN/raw
  --stage optimize
  --schema-context omit
  --model Qwen/Qwen3-8B
  --weight-precision bf16
  --budget 12
  --split experiments/specs/prompt_optimization_tacc/split.json
  --tasks experiments/specs/targeted_semantic60/tasks.json
  --source-revision GIT40
  --session-deadline EPOCH
  --generation-seconds 300
```

The runner must reserve each evaluation immutably, checkpoint exact prompts and
outputs, stop starting evaluations near the allocation deadline, and bound both
reflection and generation by remaining allocation time. A launcher termination
backup is administrative censoring, not a schema rejection or ordinary generation
failure. No retry of interrupted documents. Keep a120-second save reserve.

Finalize raw output remotely with `benchmarking/setup/finalize_headroom_results.py`,
copy the complete run directory to local `experiments/results/`, verify its
inventory locally, and only then produce authoritative analysis. A completed
process or a valid inventory alone does not establish pilot measurement validity.

## Local verification and submission handoff

`bash -n scripts/execute_prompt_optimization_vista.sh` passes. Seven mocked launcher
tests pass: absent allocation, multi-node, wrong architecture, missing image,
image-hash mismatch, incomplete dependency overlay, and exact pilot dispatch with
fresh-run protection. Seven actual native forced-span helper tests also pass.
Neither test group establishes GPU execution or integrated jump-forward.

The launcher installs only the pinned optimizer packages into a new hashed
scratch overlay using `--no-deps`, verifies GEPA import/version, and then rechecks
the pinned GPU stack. A missing dependency fails rather than upgrading Torch or
silently replacing the base environment. Current ARM source is rebuilt in the
per-run directory; the scratch OCaml/system toolchain itself is reused.

The root agent owns source sync and submission after its integration tests pass.
Example submission contract (not executed by this audit):

```bash
# Inside the authenticated Vista shell, after code sync and test approval:
export RUN_NAME="$(date -u +%Y%m%dT%H%M%SZ)__prompt_optimization_tacc_pilot"
export SOURCE_REVISION=<verified-40-character-source-commit>
sbatch --account=CCR26042 --partition=gh-dev --nodes=1 --ntasks=1 \
  --cpus-per-task=8 --time=01:00:00 --job-name=prompt-gepa-pilot \
  --output="$SCRATCH/${RUN_NAME}-%j.out" \
  --error="$SCRATCH/${RUN_NAME}-%j.err" \
  --export=ALL,RUN_NAME,SOURCE_REVISION \
  --wrap='cd "$SCRATCH/kv_cache_research" && exec bash scripts/execute_prompt_optimization_vista.sh'
```

Remote model directories exist for Qwen3-8B, Qwen3-14B, Mistral7B and the old
Mistral24B under `hf_home/transformers`; directory presence does not verify all
files or the requested revision. The launcher records the actual transferred
source file hashes as well as the supplied Git revision, because scratch syncs
need not contain Git metadata.
