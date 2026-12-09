# SchemaMason final two-Qwen results — December 9, 2026

480/480 scheduled cells completed. Both GPU workers exited 0; both pods confirmed EXITED. Raw artifacts were synced to this Mac and SHA256-verified again before this analysis.

## Main finding

SchemaMason produced schema-valid JSON on 8/60 tasks per model and refused 52/60 before generation: 45 context-admission refusals, four token-certification coverage refusals, and three compiler rejections. No observed SchemaMason invalid outputs or generation deadlines. This is evidence on the admitted subset, not a formal termination proof or broad admission coverage.

## Outcome and semantic counts

| Model | Method | Schema valid / 60 | Schema + semantics / 60 | Semantic fail among valid | Unresolved among valid |
|---|---|---:|---:|---:|---:|
| qwen8b | SchemaMason | 8 | 7 | 0 | 1 |
| qwen8b | XGrammar | 51 | 33 | 17 | 1 |
| qwen8b | llguidance | 30 | 20 | 9 | 1 |
| qwen8b | Unconstrained | 57 | 43 | 11 | 3 |
| qwen4b | SchemaMason | 8 | 7 | 0 | 1 |
| qwen4b | XGrammar | 49 | 29 | 18 | 2 |
| qwen4b | llguidance | 31 | 17 | 12 | 2 |
| qwen4b | Unconstrained | 58 | 41 | 13 | 4 |

Semantic results use the frozen revised60-facts-v1 rubric. Historical manual passes were not transferred to new outputs. Refusals and unscorable outputs are not semantic successes.

## Latency definitions and limits

- Precompiled end-to-end = validated_request_seconds: per-request initialization, admission, generation, and schema validation with a prepared schema.
- Compilation-inclusive end-to-end = schema_preparation_seconds + validated_request_seconds. Model loading, process startup, vocabulary export and semantic grading are excluded from both. These are request-level timings, not process-cold startup.
- Both are derived from one instrumented execution, not independent cold/warm repeated trials. One attempt per cell: no confidence intervals or per-task stability claim. Means and medians are across tasks.
- Main latency summaries exclude rejections and invalid outputs. Matched speedups intersect schema-valid task IDs per model/method; semantic equivalence is not guaranteed. All failed/rejected cells remain in cells.csv and the dashboard.
- GPU event timers and host wall timers overlap. Bottleneck plots deliberately do not stack or sum them.

## Matched comparisons

| Model | Baseline | Timing | Matched tasks | Geometric mean speedup | SchemaMason faster |
|---|---|---|---:|---:|---:|
| qwen8b | XGrammar | warm | 8 | 1.484× | 6/8 |
| qwen8b | XGrammar | cold | 8 | 0.792× | 1/8 |
| qwen8b | llguidance | warm | 7 | 1.164× | 4/7 |
| qwen8b | llguidance | cold | 7 | 0.644× | 0/7 |
| qwen8b | Unconstrained | warm | 7 | 1.332× | 5/7 |
| qwen8b | Unconstrained | cold | 7 | 0.681× | 0/7 |
| qwen4b | XGrammar | warm | 8 | 1.431× | 6/8 |
| qwen4b | XGrammar | cold | 8 | 0.771× | 1/8 |
| qwen4b | llguidance | warm | 7 | 1.169× | 4/7 |
| qwen4b | llguidance | cold | 7 | 0.650× | 0/7 |
| qwen4b | Unconstrained | warm | 8 | 1.330× | 5/8 |
| qwen4b | Unconstrained | cold | 8 | 0.710× | 0/8 |

These ratios compare current methods, not pre-optimization versus post-optimization SchemaMason. No complete matched before/after cohort exists here. The separate preparation pilot observed slow preparation fall from roughly 338–472 seconds to 22–32 seconds with identical token bounds, but hosts were not a controlled matched pair.

## Remaining problems and next steps

1. Admission coverage: audit the 45 context certificates per model. Extremely conservative upper bounds are not proofs of infeasibility. Tighten tokenizer-aware reachable-path bounds without changing prompts or admitting an uncertified request.
2. Four distinct-array tasks per model: extend token completion certification for fieldwise exclusions and stress-test every reachable branch before broadening admission.
3. Baseline schema failures: inspect per-task validator errors, including XGrammar warnings about approximating overlapping oneOf as anyOf. Those warnings are a hypothesis for some failures, not a verified explanation for every case.
4. Generation deadlines: retain all six censored observations. Repetition/whitespace early stopping was not enabled in this cohort.
5. Performance stability: rerun matched admitted tasks with repeated timings before claiming stable speedup. This report does not claim whole-suite state-of-the-art superiority.

Broader correctness gates remain 3/7. Local reporting correction changes eight typed certification refusals to compiler_rejection; original status, reason, and source remain available in cells.csv. Raw files are unchanged.

## Graphs

![01-outcomes](01-outcomes.png)

![02-semantics](02-semantics.png)

![03-latency-means-medians](03-latency-means-medians.png)

![04-matched-speedup](04-matched-speedup.png)

![05-bottlenecks](05-bottlenecks.png)

![per-task-qwen8b-warm](per-task-qwen8b-warm.png)

![per-task-qwen8b-cold](per-task-qwen8b-cold.png)

![per-task-qwen4b-warm](per-task-qwen4b-warm.png)

![per-task-qwen4b-cold](per-task-qwen4b-cold.png)


## Runtime bottleneck

On the eight SchemaMason completions per model, mean compilation is 4.48s (8B) / 4.43s (4B), and mean precompiled validated request is 6.35s / 6.37s. Mean CPU mask time is 1.92s / 1.90s. The slowest admitted task, M-eval-140, takes about 14.7s per model, including 7.27s / 7.11s of CPU masking. Prioritize caching/precomputing reachable mask work without changing token choices; verify token-for-token equivalence before a rerun. Baseline successful-output timings are predominantly GPU decode, but these per-method averages cover different task sets.

## Schema-invalid output details

| Model | Method | Task | Validator findings |
|---|---|---|---|
| qwen8b | XGrammar | B-kb_1028_Normalized | required: 'provisioner' is a required property |
| qwen8b | Unconstrained | B-sp_266_Normalized | additionalProperties: Additional property 'self' is not allowed |
| qwen8b | XGrammar | M-eval-267 | oneOf: {'vessel_hull_code': 'HULL-8721A', 'inspection_class': 'structural'} is not valid under any of the given schemas |
| qwen8b | XGrammar | M-eval-272 | anyOf: {'movement_calibre': 'Valjoux 72', 'case_metal': 'gold'} is not valid under any of the given schemas |
| qwen8b | XGrammar | M-eval-274 | required: 'bead_head_mm' is a required property |
| qwen8b | XGrammar | M-eval-277 | required: 'target_volume_m3' is a required property; required: 'basal_area_m2_ha' is a required property; oneOf: {'plan_id': 'FR-THR-09', 'compartment_id': 'RM12', 'harvest_type': 'shelterwood'} is not valid under any of the given schemas |
| qwen8b | XGrammar | M-eval-286 | oneOf: {'scoby_batch_id': 'KB-7F4B2C', 'fermentation_days': 14, 'starting_sg': Decimal('1.05'), 'end_ph': Decimal('3.1'), 'tea_varietal': 'herbal', 'botanical_list': ['hibiscus', 'lemon balm', 'rosehip'], 'sweetening_method': 'juice'} is not valid under any of the given schemas |
| qwen8b | XGrammar | M-eval-287 | required: 'biofilter' is a required property; oneOf: {'tank_serial': 'AQ-48231', 'turbidity_ntu': Decimal('0.7'), 'sedimentation_rate_mm_per_hr': Decimal('0.2'), 'nitrate_mgL': Decimal('0.25'), 'cobalt_trace_ppb': Decimal('0.9'), 'biotope': 'reef', 'filtration_mode': 'biological'} is not valid under any of the given schemas |
| qwen8b | XGrammar | M-eval-290 | oneOf: {'batch_tag': 'LEA-103-B', 'ripening_jar_id': 'RJ0456', 'age_weeks': 6, 'fermentation_method': 'washed'} is not valid under any of the given schemas |
| qwen8b | Unconstrained | mdonigian-eval-402 | pattern: 'Coupe NW-2026-A' does not match '^[A-Z]{2}-\\d{4}-[A-Z]{1,2}$' |
| qwen4b | XGrammar | B-kb_1028_Normalized | required: 'provisioner' is a required property |
| qwen4b | Unconstrained | B-kb_451_Normalized | oneOf: {'integer': 8080} is not valid under any of the given schemas; oneOf: {'integer': 80} is not valid under any of the given schemas |
| qwen4b | XGrammar | B-kb_859_Normalized | required: 'items' is a required property |
| qwen4b | XGrammar | B-kb_95_Normalized | required: 'items' is a required property |
| qwen4b | XGrammar | B-kb_97_Normalized | required: 'items' is a required property |
| qwen4b | XGrammar | M-eval-267 | oneOf: {'vessel_hull_code': 'HULL-8721A', 'inspection_class': 'structural'} is not valid under any of the given schemas |
| qwen4b | XGrammar | M-eval-274 | required: 'bead_head_mm' is a required property |
| qwen4b | XGrammar | M-eval-277 | required: 'target_volume_m3' is a required property; required: 'basal_area_m2_ha' is a required property; oneOf: {'plan_id': 'FR-THR-09', 'compartment_id': 'RM12', 'harvest_type': 'shelterwood'} is not valid under any of the given schemas |
| qwen4b | XGrammar | M-eval-286 | oneOf: {'scoby_batch_id': 'KB-7F4B2C', 'fermentation_days': 14, 'starting_sg': Decimal('1.05'), 'end_ph': Decimal('3.1'), 'tea_varietal': 'herbal', 'botanical_list': ['hibiscus', 'lemon balm', 'rosehip'], 'sweetening_method': 'juice'} is not valid under any of the given schemas |
| qwen4b | XGrammar | M-eval-287 | required: 'biofilter' is a required property; oneOf: {'tank_serial': 'AQ-48231', 'turbidity_ntu': Decimal('0.7'), 'sedimentation_rate_mm_per_hr': Decimal('0.2'), 'nitrate_mgL': Decimal('0.25'), 'cobalt_trace_ppb': Decimal('0.9'), 'biotope': 'reef', 'filtration_mode': 'biological'} is not valid under any of the given schemas |
| qwen4b | XGrammar | M-eval-290 | oneOf: {'batch_tag': 'LEA-103-B', 'ripening_jar_id': 'RJ0456', 'age_weeks': 6, 'fermentation_method': 'washed'} is not valid under any of the given schemas |
