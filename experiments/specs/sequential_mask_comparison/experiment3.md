# Experiment 3: original headroom44, fresh end-to-end comparison

Status: revised design, 2026-11-28. User permits four identical GPUs below $1/hour each; availability, memory fit and session duration still need to be established. No Experiment 3 GPU run launched.
Supersedes the scope of headroom44_fresh_comparison.md. Existing 12-task studies
and reasoning-timeout follow-ups remain separate cohorts.

## Question

Across the original 44 schemas, how do systems differ in successful schema-valid
completion, supported coverage, observed degeneration, and time to a valid result?
All tasks request a witness. This isolates structural reliability; it does not
measure extraction accuracy, factual correctness, or whether an LLM is necessary
for witness generation. The suite was selected for headroom, not sampled as a
representative workload.

## Frozen inputs and matrix

Use experiments/specs/structured_generation_headroom/suite44/tasks.json, original
schema files and recorded hashes: 22 SchemaBench and 22 JSONSchemaBench schemas;
24 stress cases and 20 easier controls. Keep rejected schemas in all denominators.
Never replace a schema because our compiler rejects it.

| Dimension | Primary settings |
|---|---|
| Models | Qwen3-8B, Qwen3-14B, Mistral-7B-Instruct-v0.3, Mistral-Small-24B-Instruct-2501 |
| Systems | Our engine mask 2, XGrammar any_order=False, XGrammar any_order=True, llguidance, unconstrained |
| Reasoning | Off only; reasoning-on belongs to the separate final60 experiment on TACC |
| Seeds | Seed 0 initially; additional seeds are an extension, not silently pooled |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, min_p disabled |
| Compilation | Cold primary + separate reused-artifact comparison; XGrammar one thread |
| KV reuse | Enabled within each document; no cross-task conversation reuse |
| Retries/repair | None |

220 evaluations/model; 880 primary evaluations across four models. Cache-reuse evaluations are additional and separately labeled.
Pin all four model revisions to the original manifest, decoder versions, dtype,
attention backend, compiler/runtime revisions, tokenizer and validator versions.

## Reasoning protocol

Off: no separate reasoning request; Qwen native thinking explicitly disabled.
Do not retain prompts that request reasoning in this condition. Mistral has no
native thinking switch; use a direct-answer instruction and its standard template.
The condition means no requested scratchpad, not proof of no internal reasoning.

Reasoning-on is excluded from Experiment 3. The final60 experiment on TACC is
separate and will specify native Qwen versus prompted Mistral reasoning if needed.

## Fairness and semantics

Use the same effective schema and independent validation semantics for all five
configurations. Audit historical normalization versus Draft 2020-12 interpretation before
launch; archive original/effective schemas and transformation diffs. The earlier
user decision interprets inputs as 2020-12, without legacy adapters. Explicitly
record any resulting difference from historical dialect-aware validation.

Formats remain annotations unless an assertion policy is explicitly declared;
reject duplicate keys; consistently handle one enclosing Markdown fence and
report that normalization separately. Freeze the policy before measurement.

Both XGrammar variants: strict_mode=False, max_threads=1; vary only any_order.
llguidance: lenient=False, coerce_one_of=False. No relaxed fallback after rejection.
Schema and original witness request go to baselines; our compiler generates the
schema-guided hole dialogue. Save every exact prompt. This is a system comparison,
not a claim that all systems receive identical token sequences.

## Stopping and trace evidence

Do not impose the old short per-task wall deadlines or aggregate answer-token cap.
Record checkpoints at 2, 5, 10 and 20 minutes while progressing work continues.
Actual model context, declared generation-domain limits, and authorized session
limits still apply and must be reported distinctly. Our local completion
allowances remain part of its contract; expose their effective values.

Before launch, freeze one common degeneration detector. Proposed initial rule:
a suffix consisting of >=1,024 generated tokens with exact period <=32 tokens,
plus no change in the accumulated non-whitespace decoded text across that suffix.
Stop as observed whitespace degeneration, never as proven infinite nontermination.
This deliberately narrow detector does not stop repeated substantive text or valid
large arrays solely for being repetitive. Treat legitimate long whitespace strings
as a known possible false positive, retain raw evidence, and report these stops
separately from schema violations. Implement and test the rule before the pilot;
other suspected loops require recorded manual review, not silent ad-hoc failure.

Save ordered token IDs, decoded text, finish reason, per-call phase/timing and
schema/compiler errors. Preserve decoder versions/configs for CPU mask replay.
Record per-token removed probability mass live for every constrained configuration.
Report instrumented end-to-end timing honestly, including logging/measurement cost.
A prespecified paired timing calibration with instrumentation off measures overhead;
do not subtract an estimated constant or claim those repeats are additional reliability samples. Reconstructed masks must be
labeled as such; they do not recover historical logits or probability mass.

## Metrics and presentation

1. Valid completed documents / all 44 tasks, split by model and reasoning.
2. Disjoint outcomes: valid; invalid JSON; schema violation; compiler rejection;
   preparation/runtime failure; local allowance exhaustion; context exhaustion;
   observed degeneration; operational censor; pending.
3. Valid-completion curves against elapsed time (all44 denominator). Distinguish
   censored observations; never treat their stop time as completion latency.
4. End-to-end latency, setup/compile, generation, validation, token counts, model
   calls and memory. Model loading excluded from task latency, recorded separately.
5. Paired latency on jointly valid tasks, with the subset size; all-task reliability
   shown alongside it to avoid hiding rejected/unfinished tasks.
6. Per-schema side-by-side outputs, schema/source, exact prompts, partial text and
   token/mask walkthrough. Historical screenshot shown separately from fresh runs.

Use a deterministic shuffled/balanced system order, one active evaluation/GPU,
resident model and consistent software. Prefer one >=80GB GPU class for all models:
24B BF16 weights alone are about48GB decimal, leaving insufficient room on a48GB
card for a comfortable unquantized serving configuration. Do not silently quantize
one model or split methods across hardware. All four GPUs must be the same SKU and memory capacity under the user's current
requirement. Also record clocks/power, CPU resources and software: identical GPU
names alone do not eliminate timing differences. Keep all systems for each model
on its assigned GPU. If no adequate identical devices cost below $1/hour each,
report that constraint rather than silently substituting hardware or quantization.

## Explanatory measurements: test the mechanism, not just the outcome

Hypothesis: assigning deterministic structure to the runtime reduces model work
and conflict between its next-token preferences and constraints, contributing to
more reliable completion. Masks can permit non-progressing continuations; finite
traces do not prove infinite loops or establish that masking caused repetition.

| Measurement | What it explains |
|---|---|
| Removed mass at each token | How much model preference the active mask overrides |
| Whether unmasked argmax is blocked; its rank versus selected token | Frequency and severity of interventions |
| EOS allowed and its unmasked probability | Whether stopping is prohibited or simply disfavored |
| Allowed token count and probability on whitespace/terminators | Whether repeated tokens dominate available choices |
| Exact repeated suffixes, whitespace runs, repeated keys | Observable degeneration and where it begins |
| Mass and EOS trajectories around repetition onset | Whether conflict precedes, accompanies, or follows degeneration |
| Model tokens, prompt tokens, model calls, generated JSON bytes | Total learned work, including multi-turn overhead |
| Runtime-supplied versus model-supplied output bytes | How much structure the model no longer needs to emit |
| Per-hole target/kind and local mask components | Which decision types and constraints cause intervention |
| Compile, matcher initialization, mask compute/apply and model time | Where latency is spent and what reuse saves |
| Cache hits/misses, retained bytes and fresh-state validation | Whether measured reuse is real and isolated from conversation reuse |

For each constrained step, p = softmax(logits / temperature), before hard masks
and top-k/top-p filtering. Removed mass is sum(p[token] for prohibited tokens).
Save this scalar, selected token ID, pre-mask argmax and its allowed flag, allowed
count, EOS permission/probability, phase and hole identity. Preserve exact tokens
and decoder configuration for mask reconstruction. Cache effective masks using
content hashes where practical; label reconstructed masks separately from live
measurements. Raw full-vocabulary logits need not be retained.

Report mean, median, p95, high-intervention fractions (>0.5 and >0.9), cumulative
mass, and per-task/per-hole traces. Cumulative mass is not a document failure
probability. For ours separate local syntax/value restrictions from completion
controls where instrumentation permits; do not attribute budget-forced choices
solely to schema constraints. Instrumentation must inspect the actual effective
mask, including EOS handling and active completion controls.

Prefixes/prompts differ across architectures, so these are system-level
explanations, not matched-prefix causal effects. Low mass is not proof of better
semantics or a correct mask. Compare within the same model, show schema-validity
alongside diagnostics, and keep unconstrained repetition as a reference. Do not
claim a causal reduction of looping from observational correlations alone.

## Compile once, generate repeatedly

Measure cold setup separately from warm execution using the identical effective
schema, tokenizer, options and limits. Each warm document gets a fresh runtime or
matcher state and fresh conversation/KV state; reuse immutable compilation assets,
not answers or prior document tokens. Within-document KV reuse remains enabled.

XGrammar exposes reusable CompiledGrammar and a compiler cache; its compiled
representation includes mask preprocessing. Use one persistent compiler, key the
two ordering options separately, and create fresh GrammarMatchers. For llguidance,
verify the pinned version's reusable grammar/matcher clone/reset facilities before
choosing the adapter. Caching a JSON grammar string alone is not equivalent to
caching a compiled parser. Report precisely which construction work is avoided;
do not call llguidance uncached simply because our adapter currently rebuilds it.
Our warm mode reuses the compiled plan and compatible token-mask assets, with
fresh document state. Verify identical constraints and outputs under fixed seeds
in a small cold/warm functional test before performance measurement.

Proposed bounded reuse slice: ten prespecified schemas spanning the suite's
structural strata, five independently seeded generations per schema per model
and configuration (1,000 evaluations, additional to880). These are new documents,
not retries; retain failures. Select without looking at this run's outcomes and
publish rejection counts. Witness requests do not provide distinct extraction
contexts: use repeated-context extraction tasks in final60 to make that stronger
application-level argument. Start with CPU compile/cache microbenchmarks and a
small end-to-end reuse pilot before committing to this optional full slice.

## Staging and runtime estimates

Stage1: Qwen3-8B off, first four prespecified suite tasks across five configurations
(20 evaluations); retain these in the220 total. Then the remaining40 schemas.
Stage2: other three models off,220 each, on identical GPUs. No reasoning-on batch
in Experiment3. Additional seeds/mask0/1 ablations are not primary scope.

Measured anchor: latest optimized12-task Qwen3-8B off, four original configurations
=914.0s; adding another XGrammar variant at the measured existing variant's261.3s
would give1,175.3s. Scaling44/12 yields71.8min. This is arithmetic, NOT a prediction:
any_order=True is unmeasured, the schema mix differs, instrumentation changes cost,
and previous deadlines no longer apply.

Planning allowance: Qwen8B primary ~1.5–4 GPU-hours; all-model primary ~8–20
GPU-hours, or roughly3–7 hours on four identical GPUs plus setup. These low-confidence
ranges exclude the optional1,000-evaluation reuse slice and have no hard upper
bound absent operational limits. At less than$1/GPU-hour,8–20 actual GPU-hours
would cost less than$8–20 compute, excluding storage and idle/setup time. Re-estimate
from the20-evaluation pilot and each model's first cells before expanding. Do not
reserve four devices idle while implementing missing measurement paths.


## Stopping-policy amendment (2026-11-28, latest user decision)

Supersedes the earlier no-short-deadline policy: use a five-minute (300-second)
generation cutoff per evaluation, including all reasoning and answer calls. Stop
earlier for documented clear degeneration where the frozen rule permits it.
A timeout alone is not proof of a loop. Preserve partial tokens and label the
cutoff separately from context exhaustion, compiler rejection and invalid output.
Completed historical measurements are unchanged. The already-active diagnostic
uses its existing graceful signal handler plus user_cutoffs provenance sidecars;
these distinguish user-requested stops from allocation-expiry censoring.
