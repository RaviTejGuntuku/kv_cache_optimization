# RunPod prompt-search follow-up, 2026-11-29 Central

Approved session: two L40S GPUs, $2.18/hour total plus storage, four hours;
stop deadline 2026-11-30 03:11:57 Central. All model generation is greedy,
reasoning off, mask2, fresh document KV, retained within-hole-chain KV, no
repairs or document retries. Raw results sync before local analysis.

## Fixed treatments

The first searches used 116 hidden / 114 visible metric evaluations. Both chose
the original typed seed: validation3/4 hidden and2/4 visible, no improvement.
All230 document evaluations were schema-valid. These are optimizer evaluations
with repeated tasks, not230 independent benchmark tasks.

One further hidden-schema search uses the same120 evaluation budget and3-task
reflection minibatches, with actual failed questions/answers and bounded source
excerpts added to reflection-only feedback. Source revision9c7219c0a; no generation
or scorer changes. This separately named treatment tests feedback quality.
No additional optimizer expansion is planned before inspecting transfer results.

In parallel, evaluate the typed seed on all original60 tasks with Qwen3-8B,
schema hidden. This is the selected seed from the first search, not a learned
improvement. Preserve the two expected rejections, T20 and M-eval-287.

Then screen the same frozen typed seed, schema visible and hidden, on the fixed12
with Qwen3-14B BF16, Mistral-7B-Instruct-v0.3 BF16 and Mistral-Nemo-Instruct-2407
NF4. Qwen3-8B's hidden screen is the corresponding12 records from original60;
run its visible12 separately. Never choose a better answer across templates.
Nemo's earlier empty-bundle control remains separate from the typed seed.

If trace feedback produces a different selected template, inspect it for generic
semantics and source leakage, then measure it on the same fixed12 before deciding
whether full60 confirmation is warranted. Do not claim gains from training reward.

## Reporting

Report automatic and exact-output source-reviewed semantics separately, all
schema outcomes, timeouts/context errors, prompt headroom, per-token removed mass,
and generation timings. This is prompt development, not a fair fresh comparison
against historical baseline timing. Preserve all candidates, including failures.
The final frozen four-system/cache comparison remains on TACC.

## Trace-feedback interruption and bounded recovery

The trace-feedback search stopped after saving document51 because a scorer detail
contained Decimal and the diagnostic formatter could not serialize it. This is an
optimizer diagnostic error, not a document-generation failure. Preserve that
cohort and its51 outputs. Fix719f42875 retains exact decimal digits in explicitly
tagged diagnostic values;14 CPU tests and the actual failed record pass.

Use a separate recovery search with seed1 and at most69 metric evaluations, so
the interrupted plus recovery searches together use at most120 evaluations.
The same task partitions, typed seed, masks and scorer remain unchanged. This is
not continuation from a GEPA checkpoint and is not an answer retry: no result is
replaced or selected as a replacement for a failed document. Report both cohorts.

## Matched original-wording control

After the bounded recovery search, GPU0 runs original60 once with the empty
bundle (baseline_template.json), hidden schema, same Qwen3-8B BF16, greedy,
source9c7219c0a and fixed masks/policy as typed-seed original60. The optimized
searches retained the seed, which itself differs from default wording. This
control isolates that difference on the current implementation; prior9/12 is
not sufficient to establish whole-suite behavior. Preserve both full cohorts.
No additional template search is implied by this control.
