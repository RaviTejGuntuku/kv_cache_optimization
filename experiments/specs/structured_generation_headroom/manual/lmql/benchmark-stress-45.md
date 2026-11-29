# Task45 — ClinVar batch report

Source: `../../20261108__schema_stress_24/schemas/benchmark-stress-45.schema.json` (relative to the study directory). Draft04; annotations are not assertions. Native program: `benchmark-stress-45.lmql`; case-specific native subquery: `benchmarking/grammar_headroom/manual_lmql_case45.py`; arbitrary extra values: shared `manual_lmql_primitives.py`. No runtime schema reader, compiler, validator, custom constraint operation, custom masks, repair, or retry is used.

| Original requirement | Handwritten encoding |
|---|---|
| Required root name/date/status/counter fields | Literal root scaffold; native scalar REGEX holes |
| Processing/release status enumerations | External finite regular expressions, retaining all alternatives |
| Eight possible integer counters | Canonical signed integer REGEX; optional deletion counters dispatched in root tail; no invented nonnegative bound |
| At least submissions or deletions, possibly both | Model chooses first required array key; other key remains an optional known key in root tail |
| Nonempty submissions/deletions | Array state emits its first record before exposing closing bracket; no maximum |
| Required identifiers and processingStatus | Literal per-record scaffold; identifier kind follows selected array |
| Per-record status enum | Native STATUS REGEX |
| Optional record strings, optional errors | Model-selected canonical keys; typed state dispatch; no description-derived dependencies |
| errors may be empty; input may be empty | Zero-minimum array state |
| Each error requires input and output | Literal scaffold |
| output requires nonempty errors; message requires userMessage | Literal scaffold and one-minimum message array |
| Every object is open | Unrecognized key dispatch invokes shared native JSON query |
| Optional typed known fields | Key dispatch applies their actual constraints; they cannot bypass typing as extras |
| No duplicate keys | Canonical key spelling and native `not KEY in seen` |
| Arbitrary extra nesting | Shared iterative native JSON query; no authored depth or length cap |

Canonical serialization fixes required-key order and removes insignificant whitespace; optional keys may appear in any order. Nested keys and strings use the shared canonical JSON spelling. Root strings retain the general full JSON string grammar. Every permitted decoded value remains representable: selecting the first required array only affects property order, and the other array remains available. Every nonnegative or negative integer has a canonical decimal spelling, including values originally spelled as integral decimals/exponents. Runtime token/deadline limits are experiment budgets, not translation depth restrictions.

CPU evidence: both array alternatives passed an actual tiny-random-Qwen3 execution through upstream LMQL and independently validated against the original schema. `test_manual_lmql_case45.py` reproduces those checks, including negative counters. These fixtures narrow choices only in memory and do not alter saved study inputs. They are control-flow checks, not generated accuracy. A third native fixture intersects the saved constraints with an optional deletion-errors path, exercising an empty input array, required output, and nonempty userMessage errors. Positive/negative scalar probes also check native derivative continuations at every tested prefix. Broader optional-field/extra-key probes are still required before freezing coverage.

Observed native warnings: subscript constants are reported as not explicitly supported by the compiler but compile and execute; nested query decoder settings are ignored because the parent controls decoding. No ignored schema assertions are intentionally encoded. No GPU used.


Child queries use the standard native SDK with PREFIX=current prompt, same model, output_writer and max_len, then emit the returned suffix. This preserves original context and exposes all work without relying on the pinned inline macro behavior. The CPU scaffold fixtures were repeated successfully after migration. This is API usage, not an algorithm patch.
