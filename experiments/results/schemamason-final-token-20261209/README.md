# Final four-pod token-policy experiment — December 9, 2026

This is a new cohort. Historical byte-policy results are immutable.

- Four independently guarded Secure RunPod pods; one pinned model per pod. `pods.json` records IDs/deadlines. Stock shortages produced L40 (Qwen8), L40S (Qwen14 and Mistral7), and A40 (Nemo). Compare methods within model/GPU; do not interpret cross-model timing as a hardware-controlled comparison.
- Same revised60 tasks and four methods: SchemaMason, XGrammar arbitrary order with jump-forward, strict LLGuidance with forced spans, unconstrained.
- 960 scheduled cells; one attempt per cell; seed 0, greedy, strict determinism, BF16, reasoning disabled. No retries or output repair.
- Explicit SchemaMason `max_hole_tokens=4096`, including EOS; eight-token context headroom; preserved context. Count admission refusals separately from completed valid responses and runtime failures.
- Synthetic four-arm GPU smoke on each model; the full run waits for all four smoke gates to pass. Smoke requests are separate from scheduled cells.
- Both direct wall-clock windows on each attempt: compilation-to-fulfillment and generation with prepared artifact. One attempt per cell is not a repeated-measure stability study; previous five/ten-repeat timing evidence belongs to its own historical cohort.
- Retain detailed token/mask traces, baseline prompt equality, scoring outcomes and all incomplete cells. Semantic accuracy of this changed budget policy must be measured; it is not inferred from schema conformance.
- Four maintained guard profiles, 60-second cadence, 10,740-second session limits; worker deadlines 120 seconds earlier. Stop each pod after verified result sync. Maximum compute at allocated rates for three hours each: $10.77, plus storage.

`source-manifest.json` hashes the actual deployed checkout, including existing uncommitted experiment changes. The source commit alone is not the deployment identity. `preflight-*` contains CPU-only request-admission audits. `raw/<model>/<pod>/__remote_paths/workspace/schemamason-final-token/results/` is the intended Mac raw-result path. No result is final until synced and verified.

Progress and confirmed stops are maintained in `../schemamason-runpod-status.md`. Broader correctness gates remain 3/7; this run is evidence gathering, not formal verification.
