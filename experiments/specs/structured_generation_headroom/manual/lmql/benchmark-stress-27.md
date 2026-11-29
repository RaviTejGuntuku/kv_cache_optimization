# Task 27 — SLA records

Original: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-27.schema.json`; independent jsonschema 4.25.1 without FormatChecker.

The program explicitly supplies the root id/version/type/context/terms structure. `benchmarking/grammar_headroom/manual_lmql_case27.py` is a handwritten set of named record contexts and per-record key dispatch, using native regex and Python control flow; no source schema is loaded or interpreted. Root optional properties that happen to look like definitions (`configuration`, `_schema`, `window`, etc.) are actual root properties in this schema and remain available.

| Requirement | Handwritten native encoding |
|---|---|
| Required nested records/keys | Literal scaffold in each named record context |
| Optional named fields | Arbitrary unique key generation; recognized keys dispatched to their exact typed context |
| Open additional values | Unrecognized keys remain Any through the shared unrestricted JSON query |
| Alphanumeric dictionary patterns | Decoded key `re.search` with the exact source pattern; matching values dispatched to the stated record/string/object type; unmatched keys remain unrestricted |
| Scope/configuration/metric/log/guarantee/rate/quota/compensation nesting | Explicit named-context stack, native array/object punctuation and per-key dispatch |
| Configuration value string/number/boolean oneOf | Disjoint native typed-root choice preserving all three branches |
| Arrays | Empty or unbounded repetition; no invented length/depth bound |
| Required scope name/description/type | Explicit three required strings; optional metadata/format/default preserved |
| Format/other annotations | No format assertion added |

The pattern `$` permits a final LF; native Python key dispatch retains that case. Canonical JSON serialization is documented in `primitives.md`. Compilation passed. The tiny-Qwen required-record fixture validated against the original oracle, retaining empty definitions dictionaries, billing and guarantees array. Broader nonempty dictionary/runtime checks remain audit work. No GPU execution occurred. Finite probes are not an equivalence proof.
