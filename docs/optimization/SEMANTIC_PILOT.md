# Ours-only original60 semantic evaluation

Status: original60 GPU cohort active; later changes use separate immutable cohorts.
User correction: the PRIMARY run is ALL original60, including expected rejections.
Any initial smoke checks are first cells of that same run, counted once. The12 below
are diagnostic tags, not a substitute evaluation cohort.
This precedes SGLang migration and fresh baseline runs. The goal is measured
semantic improvement, not a timing win against historical hardware.

Model: pinned Qwen3-8B revision from implementation/experiment1_gpu.py. Reasoning
off, mask2, original sampling settings, one generation per task, no retries.
Initial per-document generation deadline300seconds; compiler preparation has no
arbitrary timeout. Fresh KV per document, retained throughout JSON continuation.
Declared default value capacity4096bytes repairs the old256-byte truncation;
remaining execution defaults are recorded in the manifest.

| Original task | Diagnostic purpose |
|---|---|
| B-kb_97_Normalized | Empty dictionaries and root/member fact binding |
| B-kb_159_Normalized | Map entries and explicit false versus omitted |
| B-o60293 | Long source string and omission; separate capacity/interface effects |
| M-eval-052 | Explicit source measurements omitted |
| M-eval-176 | Field-name echo instead of supplied value |
| M-eval-219 | Enum alternatives and unique-list semantics |
| M-eval-262 | Seven source trails mistaken for three mitigation actions |
| M-eval-267 | Exact numeric spelling without forced perturbation |
| M-eval-324 | Source-supported list length and omitted measurement |
| M-eval-140 | Previously successful control |
| T19 | Previously successful control |
| M-eval-272 | Newly supported isolated at-least-one presence group |

The default runner selects all60 from the frozen old60. All12 diagnostic tags originate there. Selection follows the completed source audit,
not new model outcomes. M-eval-287/T20 remain in the60 denominators as explicit compiler rejections,
not unsupported targets to force through the model.

Entry point: implementation.optimization_pilot. Default interface json_stream;
questions is available as a separate implementation ablation if interpretation of
results requires it. Never overwrite a cohort or silently switch an interface.
Preflight checks the reference rubrics without loading model weights. GPU use
requires the explicit session authorization required by AGENTS.md.

Raw measurements: preparation/compile/link detail, setup, generation, validation,
semantic scoring, CPU/GPU memory, model prefill/decode, forced/sample tokens,
per-token removed mask mass and blocked argmax, exact token IDs and stop reason.
The current stream prototype marks frontier tokenizer-table reuse/completion
certification as unfinished rather than borrowing the legacy certificate claim.
Cold preparation is measured; cache-performance comparison comes after semantic
readiness and completed frontier persistence.

Each generation is reserved before starting. An existing reservation without a
result becomes interrupted; it is never automatically repeated. Preparation errors
and compiler rejections are separate from generation failures. Baseline inference
is not run. XGrammar TokenizerInfo is used only to export exact vocabulary bytes.

Compare against saved old-ours and historical baseline correctness on the same
IDs. Apply source-audited manual judgments only when the new output hash matches
or after a fresh source-based review. Do not transplant historical labels onto new
outputs, and do not call historical latency a matched comparison.

Before GPU launch: corrected compiler rules, original-artifact stream reachability,
exact token/mask handoff, interruption recording, feasible CPU mask cost, and
explicit declaration/testing of completion behavior must pass. Then run the approved GPU session on original60. Inspect the first completed
cells before continuing; do not repeat them or report12 as the main cohort. Preserve
partial progress at the session boundary and ask before extending billed time.

## Predeclared next cohorts — 2026-11-29

The first stream cohort exposed semantic regressions despite schema-valid outputs.
Historical plain/XGrammar correctness is a diagnostic control, with source text
the factual oracle. Do not change schemas, references, task selection, sampling,
reasoning, or generation budgets to improve these comparisons.

1. **Lexeme/whitespace correction, upstream prompt:** same original60, one fresh
   generation per task. Only the general frontier behavior changes: complete
   deterministic spans, no partial nonconstant scalar forcing, legal JSON boundary
   whitespace counted against byte limits. CPU native+adapter38tests pass; saved
   old52 outputs remain reachable,51/52references unchanged (one old byte limit).
   Whole-record canonical DFA internal ordering/formatting remains restricted.
2. **Extraction-completeness prompt:** same corrected implementation and original60,
   with an explicitly recorded prompt-style option. Source and schema remain
   unchanged and appear once; instruction emphasizes requested source facts,
   source-supported optional fields, exact identifiers and complete requested lists.
   Explicit upstream inclusion rules take precedence. Never infer unsupported facts.
   This cohort isolates prompting from the preceding mask/forcing correction.
3. **Field order, only if omissions persist:** investigate dependency-safe schema
   declaration order versus current required-first/canonical ordering. This is not
   implemented or bundled with cohorts1/2. Do not silently require optional fields
   or drop feasible alternatives to force extraction completeness.

All60 remain the evaluation scope. Any early smoke cells are part of their cohort,
counted once, with no automatic retry; controls and regressions remain visible.
Use the approved live GPU session only within its deadline. New sessions/extensions
require authorization. Do not overwrite code while a cohort is executing.

Acceptance evidence is semantic improvement on matched tasks without schema
regressions, not simply fewer output tokens or passing the formerly failing cases.
Report remaining errors and distinguish demonstrated mask interference from
unblocked wrong model choices. Historical timing remains non-comparable.

### Controller-order correction added before next-cohort launch

CPU traces prove a second structural handoff problem: M284 tanker branch emits
hazmat_certificate_id before vessel_type, while other branches emit vessel_type
first. Selecting the controller key therefore removes tanker before its value is
chosen. M276 has the analogous batch-trace/raw-milk ordering. All semantic instances
are globally reachable, but property order acts as a hidden branch selector.

The staged490179596 boundary-only snapshot has NOT been run and must NOT be
launched. The next cohort will include consistent controller-first dispatch lowering
plus the already-tested lexical/whitespace fixes, with the original prompt unchanged.
Record a new frozen revision after tests; preserve the original run. This is a
bundled structural-handoff correction, not an isolated estimate of each fix's effect.
General declaration-order changes remain separate and unimplemented.
