# Four-model headroom replay — November 27, 2026

User-authorized RunPod session: four H100 SXM 80GB GPUs in pod
`vzziafwe0zo0gd`, $17.56/hour total plus storage. Started 09:54:35 Chicago;
target results 13:00, lifecycle safety deadline 13:54:35. The guard stays enabled.

## Frozen measurement contract

- All 44 original headroom schemas, explicitly reinterpreted as Draft 2020-12.
- Four original pinned checkpoints: Qwen3-8B, Qwen3-14B,
  Mistral-7B-Instruct-v0.3, Mistral-Small-24B-Instruct-2501.
- Five methods: unconstrained, XGrammar fixed-order, XGrammar any-order,
  strict llguidance, and our compiler/runtime. Total: 880 primary attempts.
- Original witness prompt, no brevity/minimum-size additions. Original reasoning
  protocol: native Qwen thinking, prompted Mistral scratchpad, once per request.
- Sampling temperature 0.6, top-p 0.95, top-k 20; original phase-specific RNG seeds.
- 4096 reasoning tokens and 4096 final generated tokens. Our final budget is
  aggregate across holes, including their EOS tokens; no per-hole token cap.
- **No hole-count limit.** The separate compiler recursion bound remains 128.
  Our output-byte cap remains 32768 and numeric profile remains 16 significant
  digits with orders -12..12. These are explicit implementation limits.
- Original 600-second request deadline, including setup. Deadline exhaustion,
  token exhaustion, schema rejection, and runtime errors are distinct outcomes.
- Fresh schema compilers per request, shared tokenizer metadata. BF16/SDPA.
- XGrammar 0.2.8, llguidance 1.9.1, Transformers 4.57.1, jsonschema 4.25.1.
  Hardware/CUDA/PyTorch differ from the original MI355X/ROCm cohort and are logged.
- Original frozen backend representations (`handwritten-v2`) are retained with
  explicit dialect overrides and their hashes. All outputs are scored against
  the effective full 2020-12 schema; formats off, strict duplicate-key rejection,
  one enclosing Markdown fence tolerated.

## No retries

Each cell gets an immutable started marker before model work and an immutable
final record afterward. Completed cells are skipped on continuation. A started
cell without a final record remains interrupted/unmeasured and is never retried.
No repair, alternate witness, or regeneration substitutes for an unsuccessful
attempt. Runtime integration errors stop that model worker for investigation.

The pilot selects stress-35 and control-01 for each model (40 cells); those are
primary attempt IDs and are not repeated in the remainder. Separate synthetic
smokes are explicitly outside the 880 benchmark cells. All four synthetic model
smokes passed before the pilot. The unlimited-hole adapter also passed a CPU
test with 150 holes.

## Execution and evidence

At 10:29 Chicago, both Mistral workers had stopped after recording runtime
failures on stress-10: `Excluded wire outside base domain`. Dynamic key masking
passes an already-present literal key to a pattern-key exclusion overlay even
when that pattern cannot generate the literal. These failures remain primary
results; neither the runtime binary nor the mask adapter is repaired mid-study.
The runner's explicit `--continue-known-exclusion-error` flag permits continuation
past this exact diagnosed error on remaining unattempted cells. Unknown runtime
errors still stop the worker. Continuation skips all previously started cells,
records the flag and changed runner hash, and does not retry either failure.

`implementation/gpu/run_headroom_replay_four.sh` assigns one model per visible
GPU and runs its methods serially. Its `pilot` and `full` commands use the same
immutable attempt directory. The exact frozen Session source is loaded from
the original input snapshot; the runner logs source and binary hashes.

Raw artifacts: `/workspace/headroom-replay` on RunPod, synced to
`experiments/results/20261127_headroom44_replay/` on the Mac before analysis.
The independent reporter is `experiments/analysis/headroom_replay_report.py`.
The website route is `/headroom-replay`, separate from the completed 72-task run.

The compiler/runtime source matches the saved Linux build used for the previous
comparison. Only the replay harness, prompt adapter, and budget contract changed.

## Environment preflight correction

Before any primary started marker existed, the image's Torch nightly
2.8.0.dev20250319 and installed Triton 3.9.0 failed XGrammar's compiled mask warmup
(`triton_key` import error). These were initialization failures, not benchmark
attempts. The measured environment instead uses Torch 2.8.0+cu128 and Triton
3.4.0. Both original XGrammar and llguidance GPU mask paths then passed a kernel
smoke. Unused image-provided torchvision/torchaudio nightlies were removed to
avoid mismatched Torch extensions. Logs are preserved under `setup/`.

## User-authorized three-case post-fix check

The user subsequently authorized repairing the exclusion bug and rerunning only
the three failures identified at that point: Mistral-7B stress-10, and
Mistral-Small-24B stress-10 and stress-26. The patched mask subtracts only excluded
words belonging to its bounded base language; an already-impossible word has no
effect. Existing in-domain exclusions still apply. Local regression tests and
Linux mask tests passed before the reruns.

These attempts use phase `post_fix`, distinct attempt IDs, and the separate
`post-fix/` result directory. They do not replace primary failures or count
toward the 880 primary attempts. Prompts, model revisions, seeds, budgets, and
compiler/runtime binaries are unchanged; only the separately built mask-server
binary is patched. The primary workers continue using the original binary.
GPU 2 was free after its primary worker stopped; the three post-fix attempts run
serially there, without sharing a GPU with a primary measurement.

All three post-fix attempts completed. Independent validation confirms Mistral-7B
stress-10 is valid (61.8 seconds, 619 answer tokens). Mistral-Small-24B stress-10
and stress-26 exhausted the original request deadline (600.7 / 600.1 seconds,
2641 / 2358 answer tokens). Neither hit the 4096-answer-token budget or any hole
cap. The exclusion crash is repaired; completion within the deadline remains a
separate unresolved issue. The configuration and binary comparison is recorded
in `experiments/results/20261127_headroom44_replay/post-fix/verification.json`.

## Validator interruption and current feature audit

All four primary workers later stopped during scoring of stress-39. Its
`#/$defs/smiles/pattern` contains `\@`, which Node rejects in the oracle's
documented Unicode regex mode. An uncaught scoring exception prevented the four
final records from being published. This is an oracle-profile incompatibility
and harness failure, not evidence that the generated instances violate schemas.
Commit `661b9741` preserves outputs and records `validator_error` while allowing
subsequent attempts to continue. No interrupted attempt is rerun automatically.

The diagnostic regex preflight examines schema locations, preserving instance
literals and original schema text. Across all44 effective schemas and131 pattern
locations, only stress-39 has a syntax incompatibility with the fixed `uy`
oracle. No fallback regex dialect or silent source rewrite is introduced.
The preflight/harness/oracle regression group passes29 tests.

The selected feature contract is **not fully implemented**. Current GPU evidence
reaches19 distinct schemas through our compiler:10 accepted and9 rejected.
Of34 rejection attempts,12 across stress33/34/36 expose `additionalItems`
annotation handling under the explicit2020-12 interpretation;20 across five
schemas hit current policy boundaries; two stress-39 attempts hit an intersection
constructor whose complete policy eligibility remains to be established.
These partial-run numbers are not whole-suite coverage estimates.

Fresh CPU probes in `experiments/results/20261127_feature_gap_probes.json` verify
valid instances but rejected compilation for optional-field record matching,
the regular hex escape `^\x41$`, and obsolete-keyword annotation handling.
Explicit format-assertion adapters and some exact normalization/constructor
combinations remain unfinished. Bounded successful completion and production
serving integration also remain unresolved. The planned subset, implemented
feature kernels, and demonstrated end-to-end support must not be conflated.

## Approved remaining-only continuation

The user approved continuing only unfinished work after the implementation pass.
New pod `87ruyvjs2j2wdh` has four H100 SXM 80GB GPUs at **$17.56/hour total plus
storage**, with the maintained lifecycle guard enabled. This billed session runs
from 2026-11-27 21:53:20 UTC until at most 2026-11-28 00:53:20 UTC (15:53–18:53
Chicago). The earlier 13:00 target is not a stopping condition.

The restored ledger contains **365 completed attempts, four interrupted started
attempts, and 511 never-started attempts**. All 746 protected original result,
started-marker and run-metadata files were SHA-256 verified on the replacement
host. Neither completed failures nor interrupted attempts are retried. Pending
counts by model are Qwen3-8B 129, Qwen3-14B 127, Mistral-7B 128 and Mistral-24B 127.

Unlike the original frozen implementation cohort, the continuation uses the
repaired harness and current compiler/runtime. Its explicit identity is
`continuation-current-20261127`, with source and Linux binary hashes recorded
under `continuations/`. The website separates these cohorts; a combined ledger
is not presented as a single unchanged implementation experiment. The original
model revisions, prompts, sampling, seeds, 4096+4096 token budgets, 600-second
request limit and schema/profile settings remain unchanged.

Stable Torch 2.8.0+cu128 and the previously recorded decoder package versions are
installed again. Fresh Linux compilation and OCaml tests pass; all four CUDA
kernel checks pass. `continuation-20261127/launch_checked.sh` runs one synthetic
integration smoke per model outside the benchmark corpus, then launches primary
workers only if all four pass. Its immutable ledger check runs before either
stage. The updated ten-minute monitor is `headroom-continuation-progress`.

Continuation evidence and exact pending IDs are saved under
`experiments/results/20261127_headroom44_replay/continuation-20261127/`.
The separate CPU feature/coverage improvements are documented in
[the implementation completion audit](../experiments/results/20261127_implementation_completion/README.md);
they do not retroactively alter historical GPU outcomes.

The fresh environment initially lacked `protobuf`; the Mistral-7B synthetic
check stopped during tokenizer import, before generating tokens. Installing
the original observed version `7.36.2` fixed it. That failed log is retained,
and only the failed synthetic check was repeated; the three successful checks
were reused. A standalone ledger-check import path was also corrected before
any primary attempt was reserved. These setup corrections did not retry any
benchmark cell.

At the first synced primary checkpoint, all four workers were active. There
were **eight new finalized cases**, bringing the total to 373, plus four active
new cases and 499 never-started cases. All 746 protected artifacts still matched
their baseline hashes, and every new started/finalized ID belonged to the frozen
511-case pending set. Known stress39 scoring incompatibilities now produce
`validator_error` records and workers continue; these are not invalid-output
findings and no longer crash the whole worker.
