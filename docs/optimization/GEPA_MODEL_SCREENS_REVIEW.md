# Typed-seed model screens: source-grounded review

These are fixed-12 screens, reviewed using the same source-fidelity criteria as the original60 and Nemo control. Each cohort's `source_review.json` preserves automatic results and binds the exact input, schema, output and raw file with SHA256. Exact previously reviewed outputs reuse their verdict; changed outputs are inspected against the source. No raw data or scorers are modified.

| Cohort | Reviewed completed | Schema-valid | Semantic pass | Semantic fail | Unresolved | Pending |
|---|---:|---:|---:|---:|---:|---:|
| screen-qwen14-omit-typed-seed | 11 | 11 | 9 | 2 | 0 | 1 |

The final B1095 record and other cohorts are not inferred. Partial-cohort proportions must not be presented as completed 12-task scores.

## Qwen14, schema omitted: first 11

Passes: M140, S03, M176, M052, M262, M253, M286, T17 and T03. M262's mitigation actions faithfully preserve the source despite gerund/imperative differences flagged automatically. T03 produces exactly the three supplied users and their supported roles.

Failures:

- **B159:** returns an empty `spec`, omitting explicit attachRequired=true, podInfoOnMount=false and Persistent volume lifecycle mode. The alternate annotation key is acceptable because the source did not specify the key; it is not the failure basis.
- **B899:** omits the explicit list endpoint and per-record type metadata. Harmless hyphen normalization in the description is not the failure basis.

No claim that model size alone caused a difference is supported. Visibility, model family, precision, template version and decoding configuration need to accompany comparisons, and no same-model whole-document baseline has been introduced by this review.
