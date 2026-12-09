# SchemaMason refused-cohort cold/warm GPU run — 2026-12-09

User authorized one GPU and requested SchemaMason only on previously rejected
schemas, both cold and warm. Target delivery: 16:10 America/Chicago, December 9.

Pod: rt6slyqmjwdsl3, Secure NVIDIA A100-SXM4-80GB, $2.19/hour.
This is the exact pod used for the previous Qwen3-8B measurement; Qwen3-4B's previous
pod used the same GPU type. Both pinned Qwen models run sequentially on this GPU.
Restarted around 15:24 Central. Other experiment pod remains stopped; unrelated
live-demo pod is untouched. Guard enabled, 60-second schedule, two-hour hard
backstop, immediate manual stop after final verified sync. Retained disk is not deleted.

Cohort: 52 original completed-run refusals per model; see
experiments/specs/rejected_warm_cold_20261209/cohort.json. No admitted controls or
baseline measurements. Synthetic SchemaMason-only smoke precedes measurements.
Code: 0c6c70202. Native runtime and mask server rebuilt --clean-first and token tests
run before model loading. BF16, greedy, seed 0, strict determinism, TF32 off,
reasoning disabled. Same pinned model revisions and prompt bundle as prior run.
Token profile: default512, scalar128, numeric32, EOS included, per-index caps;
context headroom8. These caps differ from the original uniform4096 cohort.

Each schema is freshly prepared for its cold request, then reused for a separate
warm request. Each request has fresh document KV. One attempt per mode; these are
paired timing conditions, not retries. Cold includes compilation/preparation and
validated request; warm excludes preparation. Model loading and semantic scoring
are excluded. Cold/warm token streams must match when both complete. Refusals
remain visible. AOT failures cannot have a warm artifact and are labeled accordingly.

Remote raw: /workspace/schemamason-rejected-warm-cold-20261209/results
Mac raw: experiments/results/schemamason-rejected-warm-cold-20261209/raw
Current stage: restoring packages after restart. Initial transfer failed because
rsync was absent; no experiment cell ran. Maintained bootstrap is restoring tools.
