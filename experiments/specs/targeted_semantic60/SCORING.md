# Frozen semantic scoring: reference facts, with review status

`semantic_rubrics.json` freezes all 60 task IDs, input/schema/reference hashes,
field values and comparison rules. `implementation.targeted_semantic_scoring.score(task,
parsed_value)` returns `semantic_pass`, `semantic_fail`, or `unscored`, plus
`passed: true/false/null`, field counts and JSON-pointer diagnostics. The scorer
uses no GPU/model, never repairs output and must run after the generation timer.
Schema validity remains independently measured. A completed document that has a
semantic pass is only a joint success if independent schema validation also passes.

This is a project-defined **reference-fact agreement** rubric, not an official
upstream score or a comprehensive factuality judge. Report its name and review
coverage, rather than labeling all unresolved answers incorrect.

## Rules frozen before the four-GPU study

- Object key order is irrelevant. Numeric comparisons are exact rational equality;
  booleans are not numbers. Strings, identifiers and categorical values are exact
  unless a field explicitly names a normalization.
- Full reference-fact coverage is required, including source facts in optional
  schema fields. Missing reference facts fail. This is stricter than merely
  supplying schema-required fields and must be disclosed.
- Explicit UTC timestamps allow equivalent offsets. The calendar task scores local
  clock time without inferring a timezone. T12 allows any requested generated
  `AR-` ID matching the pattern and case-insensitive hexadecimal hash spelling.
- Explicit numeric/temporal sequences retain order. Stable-ID collection rules
  align records before comparing fields; they detect duplicates and missing IDs.
  Enumerated membership lists use multisets. Unclassified pure reorderings require
  review rather than automatically failing.
- Named free-text fields allow Unicode NFC / whitespace equivalence. Other prose
  differences require source review; they are neither automatic passes nor fails.
  Unreferenced extra output fields also require review because they may be
  source-supported or hallucinated.
- Any definite factual discrepancy produces semantic_fail even if other fields
  need review. If no definite discrepancy is found but review is needed, return
  unscored. Missing/hash-mismatched rubrics also return unscored.

## Audited source/reference ambiguity

T15 asks for laboratory notes summarizing a partial femur recovery. Its upstream
reference adds abrasion, adhering matrix, bagging and labeling details that the
source does not provide. That field is therefore always sent to review when
present, even if it exactly matches the upstream reference. Omission of the optional
field is acceptable; the other requested source facts remain checked. This prevents
rewarding a copied but unsupported reference answer. This specific audit does not
claim exhaustive verification of every upstream reference against natural-language
source material; ambiguous outputs remain auditable via the saved source and issues.

## Reporting

Report semantic pass, semantic fail and unresolved-review counts separately, plus
field-level fact agreement where useful. Never silently exclude review cases from
the denominator of a headline semantic success rate. An automatic pass is evidence
of satisfying the frozen reference-fact rubric; it is not a proof of universal
source faithfulness. Resolve review cases in a separate blinded human adjudication
cohort, keeping the original automated result, rubric version and reason. Do not
change rules in response to which system wins.

Validation: eleven tests cover all 60 rubric mappings/reference instances, generated
IDs, datetime/hex normalization, boolean/number confusion, prose ambiguity, extra
facts, collection identity/duplicates, sequence order, missing facts, task hash
changes, and T15's unsupported reference prose. Run:

```
.venv-structured-gen/bin/python -m unittest implementation.tests.test_targeted_semantic_scoring
```

## v2 source audit and correction (2026-11-29)

The GPU pilot remains generation protocol v1. Scoring v2 is an offline correction
applied symmetrically to every system's saved outputs; it does not authorize a
generation retry, overwrite original scores, or alter timing. The original rubric
is retained in git commit `6203fe3e`; v1 raw outputs retain their rubric hash. Save
v2 scores in a separate derived report with the v2 rubric hash.

The audit reviewed all 14 selected Benchson task descriptions against their full
references. Thirteen describe the substantive reference facts explicitly (including
null previous-session ID, calendar facts, Kubernetes metadata and policy values).
The Control Center task B-o60293 contains the following encoding ambiguities:

| Reference paths | Source evidence | v2 treatment |
|---|---|---|
| `control-center/confluent-license`, `control-center/keystore_secret` | No license/keystore value supplied | Optional omission or empty string accepted; invented nonempty value fails |
| `control-center/virtual_network_plugin_labels` | No plugin labels defined | Optional omission or empty list accepted; nonempty labels fail |
| `control-center/virtual_network_name` | Network disabled; `dcos` appears only as schema default | Omission accepted; default accepted; other value needs review |
| `kafka/kerberos_*_secret` (three fields) | Secret classes present/inactive; literal reference names unspecified | Schema-default spelling accepted; omission or alternatives need review |
| `control-center/ciphers` | Full cipher list explicitly supplied | Full content remains required; truncation fails |
| `control-center/virtual_network_enabled` | Explicitly disabled | Explicit factual false value remains required by the reference-fact extraction rubric |
| `kafka/client_security_protocol`, `client_sasl_mechanism`, `client_sasl_kerberos_service_name`, `kerberos_enabled` | PLAINTEXT, GSSAPI, kafka, disabled explicitly supplied | Facts remain required; omissions/mismatches fail |

JSON Schema `default` is never treated as a general runtime assignment or presence
requirement. The above exceptions are individually source-derived. They apply to
all systems, not just the pilot output that exposed the issue. The pilot output
still fails v2: six definite fact errors, three unresolved reference-name issues;
four former omission errors are removed. This is a scoring correction, not a gain
in generated-answer quality.

The same source audit confirmed B-kb_1095 explicitly asks for AdmissionReview
versions in preference order (`v1`, then `v1beta1`); v2 makes reversing that list a
failure rather than an unresolved ordering review.

Audit scope: all 14 Benchson prompt/reference pairs reviewed for default/omission
assumptions; selected mdonigian prose and generated-value exceptions were inspected
in v1 (including T15). This is not exhaustive human verification of all 46 mdonigian
records. Report unreviewed ambiguity as a limitation and retain review outcomes;
do not market this automatic metric as a complete semantic oracle. The source and
reference data have not changed.
