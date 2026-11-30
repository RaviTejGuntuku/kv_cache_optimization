# Provisional extraction60 readiness

| Gate | Status | Evidence |
|---|---:|---|
| Unmodified upstream inputs, schemas, references | 60/60 | Pinned provenance and hashes; original60 unchanged |
| New IDs and schema hashes versus original60 | 60/60 | `validate.py` |
| Independent reference schema validation | 60/60 | Draft2020-12, exact decimal multiples; format annotations not asserted |
| Source-reviewed rubrics | 60/60 | 1,437 field/container records; 15 explicit empty containers |
| Unscorable reference-only fields | 2 | o60312 Mesos expose/groups-as-subdomains; never counted as source-supported facts |
| Fixed compiler snapshot acceptance | 60/60 | Compilation only, not linking or generation |
| Policy-excluded negative controls retained | 7 | Full original records and diagnostics in separate annex |
| Independent mutation checks | 20/20 | 11 schema-invalid, 9 schema-valid but factually wrong |
| Final evaluation ready/frozen | **No** | Runtime preparation, linking, scorer implementation and source gaps remain |

## What changed

The seven rejected candidates were replaced by unmodified upstream tasks, before
model evaluation, based on declared compiler policy and source quality. The mapping
is in `policy_replacements.json`; excluded records and compiler diagnostics remain
in `policy_negative_controls.json`. No exclusions were chosen using model success,
latency or baseline results. The earlier three source-defect replacements remain
separately documented in `source_replacements.json`.

This is intentionally a supported positive suite plus a negative-control annex.
It is **not** a claim of unchanged coverage: active `not` drops from4 to0, allOf2→1,
anyOf9→7, patternProperties8→4, while oneOf11→12, minProperties1→2 and typed extra
properties9→11. Every change appears in `policy_replacements.json`. Joint exclusion,
same-instance composition, unproved oneOf exclusivity and embedded legacy semantics
remain negative controls, not demonstrated positive support.

## Compiler evidence

Binary SHA256: `67354d127b304bbdb0aeca6ee6db7965e7ab3750698c502b872f6c850d308dac`.
The existing executable was copied before invocation; no implementation edits,
Dune builds, GPU work or compilation timeouts occurred.

Mode=schema, numeric significant_digits16/orders[-12,12]. Plan execution defaults:
value4096bytes, items16, properties16, key128bytes, recursive_calls128. These are
execution policies, not compilation-size cutoffs. Pilot max_json_depth3 is not a
compiler CLI argument and still needs production preparation checking.

The current report combines53 retained measurements plus7 replacement measurements
on the same snapshot/policy, totaling31.110s. This is **not** a new contiguous timing
sweep. The raw archive preserves current outputs and superseded/negative outputs;
its SHA256 is in `compiler_acceptance.json`. Tokenizer linking and runtime validity
were not tested by this audit.

## Semantic rubric contract

Every field has an original-source quotation, original-reference value, expected
semantic value and comparison rule. Numeric lexical differences are not factual
errors. Meaning-preserving text, equivalent timestamps, explicit unknown values,
name aliases and omission policies are recorded. Empty containers are reviewed
because an empty strategy object or empty requested list can carry meaning.

These are source-reviewed **rubric specifications**, not a completed general-purpose
executable semantic scorer. Twenty independent schema mutations are checked locally;
they do not certify all1,437 comparisons or any model output.

Reference defects are explicit rather than silently copied into scoring:

- o60312: two Mesos booleans lack source support; excluded from required fact scoring.
- sp310: reference overescapes the regex; expected follows original source. The
  unspecified outer iglu version key is not an exact-match factual requirement.
- kb112: reference overescapes embedded features.json; compare the source's decoded
  booleans. Original task and reference bytes remain intact.
- o76577: HTTP wire-terminator notation is ambiguous; score method/path/version,
  without claiming exact CR/LF bytes are grounded.
- o71528: generated schema keywords are data; they do not establish compiler support
  for the inner schema's assertions or require its satisfiability.

See `source_dispositions.json` and per-field notes before implementing scoring.

## Remaining gates and genuine sourcing gaps

1. Run production artifact preparation/tokenizer linking with the intended policy;
   compiler acceptance alone does not prove the source answer fits execution limits.
2. Implement and test executable semantic comparisons, including the ambiguity
   dispositions above; inspect whether any needs a narrower scoring policy.
3. No qualified source-grounded positive tasks were found for dependentRequired,
   contains/minContains/maxContains, propertyNames, prefixItems, active recursive
   references or unevaluated closures in the inspected upstream pools. Do not claim
   full coverage or silently author supplements. Existing source inventories explain
   corpus counts and exclusions.
4. Freeze sources, rubric/scorer version, policies and hashes before model evaluation.
   Benchson training split is development data, not held-out generalization evidence.
