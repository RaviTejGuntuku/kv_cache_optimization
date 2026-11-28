# Vista: incomplete-case rerun without artificial token budgets

Authorized by the user's request on November 27, 2026 to rerun all timeouts with improved compiler planning, no token restrictions, and use TACC instead of RunPod. That request authorizes preparing and executing this experiment; no additional implementation permission is needed. Project GPU Execution Authority permits agent submission after stating node count, partition and runtime. The user retains responsibility for building/publishing container images.

## Question and selection

Does the current compiler-owned concise prompt interface complete cases that previously exhausted context, reasoning/answer budgets, or the 600-second deadline when artificial token caps are removed?

Freeze all 18 **ours** incomplete model–schema pairs from the final original replay: 6 deadlines, 7 context limits, 3 answer-token limits and 2 reasoning-token limits. Include cases from both original and continuation checkpoints. This includes the three cases recovered by the separate concise rerun; all selected pairs receive exactly one new measured attempt under this new configuration. No repair or retries within an attempt. Explicit original-attempt IDs and hashes preserve provenance. Compiler rejections, invalid outputs, runtime exceptions and the four interrupted records are outside this selection. Baseline reruns are not part of this diagnostic experiment.

## Changed configuration

- Current OCaml compiler prompt contract and concise renderer; same native constraints, 32768 output bytes, numeric profile and recursion bound as the preceding concise run.
- No aggregate answer-token limit and no artificial per-hole limit. No reasoning-token limit. The model's actual configured context window still limits each call; token masks may use available context capacity for completion feasibility. This is a context boundary, not a 4096-token experiment budget. Do not substitute an arbitrary huge integer and call it unlimited.
- Remove the 600-second request deadline. Only the finite Slurm allocation deadline applies, with a short reserve to save data. Allocation exhaustion is reported as job-walltime censoring, never as proof of nontermination or schema unsatisfiability.
- Same four pinned models, same tokenizer revisions, original task/schema, one shared reasoning phase, same sampling and phase-specific RNG seeds. No hidden brevity instruction or truncation.
- Hardware changes to Vista Grace Hopper (ARM64). Rebuild OCaml/C++ native binaries for ARM64. Verify the existing pinned Apptainer image rather than copying x86 binaries. Record actual GPU/software/binary hashes. Existing Vista contract uses Torch 2.9.0+cu128 versus previous RunPod 2.8.0+cu128; disclose this difference rather than claim a token-only controlled comparison.

## Metrics and preservation

Capture actual reasoning and answer tokens (including EOS), hole count, peak and cumulative input tokens, elapsed walltime, compiler/mask/model timings, exact prompts, partial outputs, final JSON and independent validity. Record context limit, byte/generation limit, runtime error, compilation rejection, job-walltime censoring and successful completion separately. Persist progress/checkpoints while long attempts run; final records and started markers are immutable. A killed attempt must remain interrupted, not be silently rerun. Do not cap holes.

Use a separate timestamped run directory under `$SCRATCH/headroom_results/`. Keep raw data on Vista until synced to the Mac and checksum-verified. Analyze and update the website only from verified local artifacts. Do not replace existing primary or concise cohort outcomes. Longer generation may repeat until context/byte limits; completion is an observation, not a claimed guarantee.

## Pilot and rollout

1. Read-only account/queue/image inventory; resolve actual allocation and qlimits.
2. ARM64 build/runtime smoke, then synthetic constrained hole generation. Proposed first diagnostic allocation: one GH node, `gh-dev`, one hour. No benchmark case until all dependency and native-mask checks pass.
3. Pilot one selected model–schema pair that previously hit an answer-token limit (Qwen3-14B stress41). This is the first immutable attempt of the new experiment and must be reused, not rerun, in the full selection. Verify there is no 4096 cap and token/partial-output accounting survives interruption. Success is not required for an honest measurement; schema-violating success, lost accounting or broken runtime blocks scaling.
4. Size subsequent `gh` allocations from measured pilot runtime and remaining allocation. Prefer independent per-case jobs so a long request cannot starve all later cases; each one loads its pinned model. State node count, walltime and job IDs before/after submission. Keep already-started attempts protected.

## Remaining operational facts to verify

Allocation/account balance and queue limits; dependencies/build tools present in existing image; current compiler ARM64 build; pinned model cache; native GPU mask compatibility. No new RunPod session. If image changes are necessary, prepare the precise change for the user to build/publish.

Verified allocation identifier: `CCR26042` (case-sensitive TACC accounting name; Slurm association listing lowercases it). A lowercase submission was rejected before a job existed.

## First Vista diagnostic

Job `1175799`, one `gh-dev` node under `CCR26042`, started and exited after seven seconds at the native-toolchain inventory. The existing image lacks `opam`. No synthetic model call or measured attempt started. Raw setup artifacts were pulled into `experiments/results/20261128T004627Z__headroom_unlimited_vista_pilot` and all three inventoried files verified locally. This setup failure does not consume any of the 18 selected model–schema attempts.

Next step: install an ARM64 user-space OCaml/JSON build prefix under scratch, without changing or publishing a container image, then rerun setup and the first pilot in a fresh result directory.

## Verified pilot and rollout

Pilot `20261128T015905Z__headroom_unlimited_vista_pilot` passed independent schema validation; all 22 raw inventory files verified locally. Qwen3-14B stress41 used 823 reasoning and 6049 answer tokens in 779.896 seconds (excluding model loading), reaching the retained 32768-byte boundary. This demonstrates completion under the retained byte limit, not natural termination.

`rollout.tsv` selects the remaining 17 pairs, excluding this pilot. Each gets an independent one-node `gh` job with a two-hour walltime and a 120-second save reserve. Four dependency chains limit concurrency to four nodes. Maximum requested rollout is 34 node-hours; jobs exit earlier when done. A two-hour allocation gives substantially more headroom than the 13-minute pilot but can still censor cases; report that explicitly. Native CPU checks remain per job; synthetic GPU smoke was passed in the pilot. No prompt changes or retries.

Queue adjustment (November 27): user authorized moving one unstarted case to `gh-dev`. Job `1176024` (Qwen3-8B, stress27) moved in place from `gh` to `gh-dev`, retaining its one-node, two-hour limit, job ID and dependency links. No duplicate job or benchmark attempt was created. Remaining jobs stay on `gh`.
