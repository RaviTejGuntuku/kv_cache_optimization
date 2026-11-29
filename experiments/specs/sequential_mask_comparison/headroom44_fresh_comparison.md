# Fresh headroom44 comparison

Requested 2026-11-28. Preparation only; no GPU evaluation launched by this document.

## Question and frozen tasks

Can each system produce one schema-conforming document for each of the original
44 schemas? Reuse suite44/tasks.json and its schema hashes; do not select only
schemas accepted by our compiler. The historical suite contains 22 JSONSchemaBench
and 22 SchemaBench schemas, split into 24 stress cases and 20 easier controls.
All requests are witness generation, not source-grounded extraction. Report this
as a targeted conformance stress study, not representative semantic quality.

## Initial comparison

- Qwen/Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218.
- Reasoning off, seed 0; temperature 0.6, top_p 0.95, top_k 20.
- Our current engine with mask 2, XGrammar, llguidance, unconstrained: 176 evaluations.
- All four systems freshly measured on the same GPU/software environment. Freeze
  implementation revision and packages before launch; preserve historical results.
- XGrammar compilation uses one thread, cache disabled, strict_mode=False,
  any_order=False; llguidance lenient=False, coerce_one_of=False.
- Cold compiled artifacts, within-document KV reuse. Report compile/setup,
  generation, validation and end-to-end time separately; exclude shared model load.
- No retries or silently repaired output. Keep compiler rejection, invalid JSON,
  schema violation, runtime failure, context exhaustion and operational censor
  separate. Include every selected schema in the denominator.
- Time checkpoints do not automatically terminate progressing generation. Before
  execution, freeze a common evidence-based degeneration stopping rule. Record
  raw token IDs and text, and decoder mask reconstruction metadata; no inference
  that a finite repetitive sequence proves infinite nontermination.
- Audit historical normalization versus current Draft 2020-12 interpretation
  before launch. Record transformations and use identical effective schemas and
  validation rules across all systems. Do not silently present a dialect change
  as an exact replication.

## Presentation

Per-schema side-by-side outputs, outcome and timing; stacked outcomes over all44;
valid-completion-versus-time curves; paired latency on jointly valid tasks.
Historical screenshot results are context, never mixed into fresh latency data.
The historical study enabled reasoning, used 4096 reasoning and 4096 final tokens,
then continued unfinished cases for up to five additional minutes without a new
 token cap. This proposed reasoning-off experiment is a new controlled comparison,
not an exact historical replay. It does not assess extraction accuracy or prove
universal schema conformance.
