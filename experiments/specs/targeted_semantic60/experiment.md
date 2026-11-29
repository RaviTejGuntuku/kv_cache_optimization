# Four-L40S Qwen3-8B study — 2026-11-29

Authorized by the user: four L40S GPUs on RunPod, including the existing L40S.
All four quoted $1.09/hour each, $4.36/hour combined plus storage. Four-hour
lifecycle guards remain enabled. 6–7 AM Central is a completion target, not a
measurement cutoff or authorization to disable guards.

## Frozen workload and settings

Use this directory's tasks.json: 60 unchanged upstream semantic tasks, 20
performance-opportunity, 25 rich-constraint, 15 extraction controls. All selected
outcomes remain in results. Semantic evaluation is defined separately in
semantic_rubrics.json; unresolved judgments must be marked for review, not passed.

Qwen/Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218; BF16, SDPA;
reasoning off; seed 0, temperature 0.6, top_p 0.95, top_k 20. Same tokenizer and
software hashes across workers. Ours mask mode 2; XGrammar 0.2.8 ordered
(any_order=False), one compilation thread; llguidance 1.9.1; unconstrained.
Same whole-document task facts; no references in model prompts. Mask-removed
mass is recorded per token before top-k/top-p. Preserve KV between our holes,
reset it for each document. No automatic retries, repair, or output-dependent
selection. Independent benchmark validation is outside primary latency.

Three same-seed cold/resident pairs per task and system: 1,440 scheduled records.
Complete repetition zero before advancing on each worker. Repeats estimate timing
variation, not independent semantic reliability. Keep task pairs on the same GPU;
balance task IDs across four shards, rotate system order, serialize generation per
GPU. A skipped known-loop repetition is explicitly recorded without invented timing.
Report infrastructure failures separately; corrected reruns get distinct records.

## Measurements and staging

First run real selected tasks as pilots, retain them when protocol-identical. Verify
Node regex oracle, native binaries, model revision, package versions, per-token
mass, fresh-session behavior, semantic-scoring records and all four systems.
Then extend the same immutable run to the remaining tasks/repetitions.

Primary timing: preparation (compilation, linking, certification), setup, generation,
and their sum excluding independent validation. Resident preparation is zero;
create a fresh matcher/executor and document session. Report independent validation
and semantic scoring separately. Report median and range across three successful
same-task timings; do not turn failures/skips into latency wins. Record input/output
tokens, hole calls, prefill/decode/mask costs, CPU process-tree RSS and GPU allocation
and peaks. Memory attribution caveats from the 12-task study remain applicable.

Artifact disk-save/load and memory diagnostics run separately from GPU measurements,
not concurrently with timed generation on the same node. Do not mix filesystem
cache states or call resident execution disk loading. Native retained artifact size
and serialized file bytes are distinct. The prior 12-task disk study remains a
separate cohort, not substitute measurements for these new schemas.

Generation deadline: 300 seconds per document, unchanged from the 12-task study.
No arbitrary compiler-plan size cutoff; compilation failures and operational
interruptions are separate. Preserve partial outputs and known-loop evidence.

Sync raw artifacts to the Mac continuously. Derive analysis/graphs only locally.
Freeze source and binary hashes in each shard; pilot failures requiring code changes
must be corrected before the full study, without silently merging implementations.
