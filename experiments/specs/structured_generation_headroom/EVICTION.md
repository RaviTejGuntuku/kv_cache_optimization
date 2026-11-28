# H2O versus PASK: accuracy under KV memory pressure

Status: revised November 12, 2026 following the user's selection of **all four models and H2O versus PASK**. Design only; no additional GPU work launched. Replaces the earlier single-model, one-time recency eviction proposal.

## Question

At matched measured KV memory budgets, how do H2O and PASK affect original-schema compliance relative to full KV across the four models from the running National Compute study?

Use the same 44 frozen schemas (24 stress, 20 easier), original-schema independent scorer, BF16 model weights, exact model/tokenizer revisions, reasoning/final boundaries and 4,096-token final budget. These tasks accept any schema-valid instance: the endpoint is schema compliance, not factual accuracy or correct function arguments.

## Models and matrix

| Model | Immutable revision |
| --- | --- |
| Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 |
| Qwen/Qwen3-14B | 40c069824f4251a91eefaf281ebe4c544efd3e18 |
| mistralai/Mistral-7B-Instruct-v0.3 | c170c708c41dac9275d15a8fff4eca08d52bab71 |
| mistralai/Mistral-Small-24B-Instruct-2501 | 9527884be6e5616bdd54de542f9ae13384489724 |

Primary comparison: **same XGrammar decoder in all arms**, full KV once, H2O at 75/50/25% memory, and PASK at 75/50/25% memory. Maximum: **4 × 44 × 7 = 1,232 final continuations**, plus calibration and correctness checks. Full KV is shared within a model/task, not duplicated per policy.

Hold decoding constant to isolate cache policy. The previous unconstrained and llguidance results remain contextual evidence, not interchangeable controls. A complete llguidance replication would add 1,232 continuations and require a validated parser adapter; it is secondary. Unconstrained PASK would require a separately defined observational-parser variant and is not silently included.

Freeze exact final-prefix IDs from each model/task's original unconstrained reasoning record and reuse them across all seven conditions. Report incomplete reasoning as ineligible, without substituting another decoder's trace or retrying until success. Reconstruct prefixes afresh; do not share tokenization or reasoning across models. Measure new full-KV controls through the same backend as the policy arms.

## Policies and intervention

[H2O](https://arxiv.org/abs/2306.14048) balances recent positions with accumulated-attention heavy hitters. The repository has a GQA adaptation that sums attention over query heads sharing each KV head and reserves recent entries. Freeze reserve, prefill scoring, tie breaking and per-head selection before measurements. Check scores against a small explicit-attention reference and disclose deviations from the official implementation.

[PASK v2](https://arxiv.org/html/2608.28276v2) uses parser-transition tags, layer groups, offline calibration and release/INT4/BF16 actions. It manages generated history and includes prompt compression. Locate and pin its implementation and artifacts; a hand-written structural retention heuristic must be labeled an adaptation rather than PASK. Parser-frontier access, mixed-precision attention and model-compatible tables are feasibility requirements. ROCm compatibility is unverified.

This supersedes the single pre-final deletion step. Reconstruct the frozen final prefix, apply each method's validated prompt/history treatment, and manage KV throughout final generation. Reasoning itself remains uncompressed in this study. If only generated-history management is implemented, label that narrower result explicitly; it is not full end-to-end PASK.

Match **memory**, not retained-token count. Budget denominator: hypothetical full BF16 KV at the same logical processed-token count. Numerator: live KV, policy metadata, quantization scales and mandatory retained buffers. Report payload-only ratios and total allocated/reserved GPU peaks separately. Record achieved ratios throughout generation, transient workspaces and any budget violation. Infeasible protection floors are reported as infeasible rather than silently relaxed. Match prompts, constraints, sampling and recent-window rules where compatible; document any unavoidable policy differences.

## Calibration and evaluation separation

Keep all 44 evaluation schemas, their traces and outcomes out of policy calibration and hyperparameter selection. Identify a disjoint development/calibration cohort, check source IDs and schema hashes for duplicates, and freeze it before implementation. Give H2O a declared tuning budget on the same held-out development cohort.

Obtain or calibrate artifacts for each model/tokenizer/parser mapping. Any transfer of published tables must record the source model/workload and be validated; do not assume one model's table applies to all four. Save calibration cost and frozen decisions separately from evaluation. Locating the implementation, selecting the held-out cohort and establishing backend compatibility remain outstanding preparation tasks.

## Incremental verification and pilot

1. Verify all four models: no-eviction equivalence, original rotary positions, causal masks, physical deletion, H2O scores, parser tags, quantization/attention correctness and table compatibility. Freeze numerical tolerances before execution; compare greedy continuations and fixed-prefix logits against the original path. Include short, middle and maximum-length prefixes. Sampled equality alone is insufficient.
2. Small quality pilot: two schemas per model, one stress and one easier, with full KV plus H2O/PASK at 50/25%: **40 continuations**. Select each cohort's median schema-token length using that model's tokenizer, tie breaking by task ID, before seeing outcomes.
3. Expanded pilot if feasible: six schemas per model, taking minimum/median/maximum schema-token lengths within each cohort, with those five conditions: **120 continuations**. Also validate a 75% point for each policy/model before scaling. Pilot reuse requires immutable configuration/source equality and explicit provenance.
4. Full target: all four models and 44 tasks, admitting complete seven-condition model/task blocks in a frozen balanced order. Expand only after Mac verification and a measured remaining-lease forecast. Report partial coverage honestly; do not drop slow or unsuccessful models to declare completion.

Sparse cache execution must preserve logical positions separately from storage length and use fresh affected logits. Verify against an independent small attention reference. Retained tensors must not keep the entire original storage live; quantized pools must not conceal BF16 shadow copies. Retained states and fixed reasoning can still carry information about deleted history, so this is not complete information erasure. The [pinned Transformers cache guide](https://huggingface.co/docs/transformers/v4.57.1/cache_explanation) explains ordinary cache/mask coupling; sparse mixed-precision compatibility still needs hardware validation.

Require real pressure, exact byte accounting, useful raw intervention traces, sealed inventories, checksum verification and independent rescoring on the Mac. Distinguish unsupported schemas, malformed JSON, schema violations, token truncation, deadlines and infrastructure failures. Measurement validation can pass even when accuracy falls.

## Analysis

For each model, plot pass rate against achieved KV memory fraction, showing H2O, PASK and full KV. Report paired pass→fail/fail→pass counts, differences at matched cost, task-level uncertainty, and stress/easier strata. Show scheduled-cell dispositions, reasoning eligibility and decoder coverage, then a secondary supported paired subset with explicit denominators. Do not select tasks retrospectively for baseline success.

Report output length, first-final-token latency, intervention time, decode time, KV trajectory and peak GPU memory. Include prefix reconstruction, score collection, parser and dequantization overhead. If backend changes are needed, run full KV through that backend and keep original National Compute timing results separate. Few baseline passes limit statistical power; schema compliance alone cannot establish semantic correctness.

## Lease and coexistence

The current controller records **November 12, 5:31 p.m. Central compute cutoff** and **6:01 p.m. Central lease expiry**. Reconfirm before execution and preserve the retrieval reserve and request-admission margin. No extension or node lifecycle action is included.

Prepare a separate source snapshot/output directory while the original study runs. Prefer execution after its workers finish and raw outputs are secured. Do not change its mounted source, container or controller. Once released, eight GPUs allow two workers per model, subject to CPU affinity and memory isolation; this assignment does not establish runtime feasibility.

Calibration, mixed-precision integration and four-model pilots add unmeasured cost. Forecast them alongside model loads, long outputs, finalization and copying. Reuse the image only if it supports the validated method; image builds remain subject to the user's existing instructions. Continuously copy sealed raw artifacts to the Mac. If faithful integration consumes this lease, report that boundary instead of renaming a simpler heuristic PASK.

Next preparation: pin PASK implementation/artifacts, freeze held-out calibration data, and verify all four backend contracts. Model/policy scope is selected; faithful implementation and runtime feasibility remain to be established.
