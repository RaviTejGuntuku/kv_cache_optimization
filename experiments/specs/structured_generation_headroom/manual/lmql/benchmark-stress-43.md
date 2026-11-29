# Task43 — OSC-EM dataset

Source: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-43.schema.json`, Draft201909. Program `benchmark-stress-43.lmql` calls the hand-authored native `records43` query in `benchmarking/grammar_headroom/manual_lmql_case43.py`; scalar and optional-key terminal constants are in `benchmark-stress-43.patterns.json`. Every instruction schedule and branch was written manually. The runtime accepts named program entry points, never schemas, schema keywords, or arbitrary record descriptors. No validator, custom constraint operation, mask engine, output repair, or retry is invoked during generation.

| Formal requirement | Native program encoding |
|---|---|
| Root required acquisition/instrument/sample/organizational | Literal root scaffold and four typed native subqueries |
| Root additionalProperties true | Shared object_tail, excluding the four supplied keys |
| Every reachable referenced record additionalProperties false | Canonical key hole plus completed-key allow-list check; known mandatory keys already emitted |
| Each record required members | Explicit per-record literal/value instruction schedule |
| Optional known properties | Native canonical string key choice and typed branch; seen-key exclusion retains each optional member once |
| Nullable number/integer/string/boolean properties | Model selects `(null)?`, then native scalar hole when nonnull |
| Nullable referenced records and arrays | Same native null/nonnull control, followed by the referenced program or array state |
| Array element references, no minimum lengths | Native empty/nonempty array choice; iterative native element/tail states, unbounded length |
| QuantityValue | Closed unit string/value number object; no invented sign bound |
| Organization/assembly/molecule enums | Native finite REGEX preserving every value |
| Email anchored pattern | Canonical ASCII email plus optional canonical escaped terminal newline, retaining Python `$` semantics |
| date_time $ref Any intersected with anyOf string date/date-time | Native unrestricted JSON string; both format keywords are annotations under the oracle policy |
| Specimen.temperature minimum0 | Applies only to numeric instances; its object/null union therefore receives no additional sign restriction |
| Unreferenced Person/EMDataset/Series definitions | Do not impose assertions on root instances; no invented fields or requirements |

Canonical serialization emits required members in a fixed order, then optional members in model-selected order, without insignificant whitespace. Shared canonical JSON string spelling retains all decoded strings. Email values use literal allowed ASCII and an optional `\u000a` ending. All asserted strings have no decoded length bounds. Closed record graphs are finite; arbitrary open root extra values use the shared iterative JSON query with no authored depth bound.

CPU checks: the full root scaffold executed with tiny random Qwen3 CPU weights and independently validated against the original schema. The fixture exercises all four required record families, nested quantities, and empty author/funder/molecule arrays. Native email/enum positive and negative probes passed, with derivative continuation checks at every tested prefix. Optional-field/null/nonnull/full-array paths still need broader native fixtures before freezing coverage; the source does not intentionally drop any reachable assertion.

Observed warnings: constant subscript expressions reported as not explicitly supported; nested decoder settings ignored because parent decoder controls the subqueries. No GPU execution or generated-accuracy result.


Child queries use the standard native SDK with PREFIX=current prompt, same model, output_writer and max_len, then emit the returned suffix. This preserves original context and exposes all work without relying on the pinned inline macro behavior. The CPU scaffold fixtures were repeated successfully after migration. This is API usage, not an algorithm patch.


A final derivative audit found that the native finite Acquisition key regex lost beamtilt when beamtiltgroups was also an alternative, even from the empty prefix. Optional key holes therefore use the shared canonical unrestricted string grammar, then ordinary native-program control checks membership in the exact handwritten allow-list and raises a terminal constraint_failure for an unknown closed-object key. All permitted optional keys remain possible; closed-key enforcement is completed-value enforcement rather than prefix masking.
