# Object-key overlap: scope decision and benchmark screen

2026-11-24. Original cached schemas, not rewritten schemas. This is a static
coverage screen, not measured acceptance by an implemented compiler.

## Decision and interpretation

Reject overlapping `patternProperties` rules applying to the same object.
For the stricter interpretation of "no overlapping key rules", also reject a
declared `properties` key that matches a `patternProperties` rule. Count the two
restrictions separately so the latter can be revisited without changing the framework.
Do not silently ignore a matching rule, give declared properties priority, or
remove valid keys from an accepted schema. Do not reject separate objects merely
because they reuse the same pattern. `propertyNames` filtering is a separate concern.

Overlap is legitimate JSON Schema, sometimes useful, and not inherently bad design.
The restriction simplifies exact compilation; it is not a standard requirement.

## New key restriction alone

| Cached pool | Total | Pass stricter local screen | Reject: pattern/pattern | Additional rejects: declared key/pattern |
|---|---:|---:|---:|---:|
| Benchson | 150 | 150 | 0 | 0 |
| mdonigian | 500 | 500 | 0 | 0 |
| ExtractBench | 5 | 5 | 0 | 0 |
| JSONSchemaBench test | 2,855 | 2,840 | 1 | 14 |
| SchemaBench Complex subset | 888 | 882 | 4 | 2 |
| SchemaBench Escape local | 825 | 817 | 3 | 5 |
| Total | 5,223 | 5,194 | 8 | 21 |

Eight schemas (0.15%) fail the pattern/pattern rule; 29 (0.56%) fail the
stricter rule. Neither changes coverage in the three cached semantic-task pools.
This is not a claim about missing benchmark splits or upstream revisions.

## Combination with earlier screens

The following joins the key restriction to the existing interacting-composition
screen and the existing conservative-conditional syntactic screen, by benchmark,
record ID, and schema hash. A rejection takes precedence over an unresolved case.

| Pool | Pass these three screens | Outside a screened restriction | Needs review |
|---|---:|---:|---:|
| Benchson | 125 | 1 | 24 |
| mdonigian | 416 | 84 | 0 |
| ExtractBench | 5 | 0 | 0 |
| JSONSchemaBench test | 2,497 | 31 | 327 |
| SchemaBench Complex subset | 674 | 33 | 181 |
| SchemaBench Escape local | 608 | 39 | 178 |

These are NOT total support numbers. Array feasibility, restricted object
uniqueness, regex support, numeric exclusions, dialect handling, dynamic-reference
rejection and reference resolution are not jointly certified here. The older
composition screen still sends static recursion to review even though bounded
recursion is now an architectural target. The conditional screen is deliberately
conservative, not an assertion that excluded conditionals are intrinsically hard.
Do not add per-feature rejection counts: many schemas fail multiple screens.

## Concrete corpus examples

1. **Rejected: JSONSchemaBench `JsonSchemaStore/ansible`.** At
   `#/$defs/ansible.builtin.import_playbook`, patterns include `name`, `tags`,
   `vars`, and `when`. These are unanchored. For example, `nametags` matches
   both `name` and `tags`. This demonstrates overlapping key rules, not a claim
   that the associated value intersection is empty. Adding anchors changes the
   original accepted language and must be scored as a rewrite.

2. **Rejected only by the stricter rule: JSONSchemaBench `Github_hard/o23178`.**
   At `#/definitions/contact`, the source contains this excerpt:

   ```json
   {
     "properties": {"X-twitter": {"type": "string"}},
     "patternProperties": {"^X-": {"type": "string"}}
   }
   ```

   Both constraints agree. This is a useful extension-field convention that a
   blanket ban intentionally excludes. `{"X-twitter":"alice"}` satisfies the
   excerpt; it is not claimed as a complete instance of the original document.

3. **Rejected: SchemaBench Escape row 265.** `#/definitions/topics` has
   `^x-` and `^[^.]`. The key `x-a` matches both. This is a genuine regex-language
   overlap, independently of which values satisfy the associated schemas.

4. **Passing disjoint example from the corpus.** Several package schemas use
   `^[^*]+$` and `^[^*]*\\*[^*]*$`: keys without an asterisk versus keys with
   exactly one asterisk. Multiple patterns alone are not a rejection.

Every rejected pattern pair has a concrete witness checked using Node's
JavaScript `RegExp`. Full fragments and record hashes are in
[the machine-readable audit](key_overlap_audit.json).

## Other generators: what to borrow

| System inspected | Approach and tradeoff | Borrow for this project |
|---|---|---|
| [Witness Generation for JSON Schema, 2022 version](https://www.lamsade.dauphine.fr/fileadmin/mediatheque/lamsade/documents/Rapport_HCERES/portfolio/pole3/3_Paper_VLDB_22.pdf) | Algebraic normalization and object preparation split overlapping name languages and combine value constraints. Section 9.6 explicitly identifies overlap as a source of exponential object preparation and reports costly declared-key/pattern cases. The studied language excludes `uniqueItems`; this is not a full 2020-12 implementation. | Exact language operations, normalization, feasibility reasoning, and adversarial examples. Do not equate generating one witness with preserving all semantic alternatives. |
| [hypothesis-jsonschema source](https://github.com/python-jsonschema/hypothesis-jsonschema/blob/master/src/hypothesis_jsonschema/_from_schema.py) | Collects all value schemas matching a generated key and calls `merged_as_strategies`. Merges where possible, with validator filters; object dependencies can reject generated elements. Arrays use canonical equality for uniqueness and filtering for `contains`. Broad test-data generation, not our retry-free serving contract. | Canonical JSON equality, schema simplifications, and test cases. Use as a comparison tool within its supported dialects, not a correctness oracle for all 2020-12 features. |
| [JSON Schema Faker, inspected commit 92cc30b](https://github.com/json-schema-faker/json-schema-faker/tree/92cc30b1f8d6dad904456f72d1fdb80b62651d68) | Object code merges matching pattern schemas. Array code retries duplicate generation up to 50 times in relevant paths and inserts/replaces items for `contains`. These are pragmatic generation heuristics, not proof of complete alternative-preserving compilation. | Per-type generation interfaces, optional-field handling, reference infrastructure, fixtures. Do not import retries, replacements, or depth-bound stub values into our serving semantics. |

Use a tested regular-language library for intersection emptiness instead of
implementing regex algebra from scratch. Pairwise DFA intersections suffice to
reject overlap; no enumeration of all pattern combinations is required for this
policy. Library regex dialects and Unicode behavior require explicit compatibility
tests before being used as compiler proof machinery.

Follow-up design clarification: bounded retries may be evaluated if cheaper than
exact static planning, but one-shot conformance remains the primary goal. Thus
filtering/rejection methods above are comparison candidates, not categorically
forbidden. Report local retries, first-attempt success and eventual success
separately. Retry exhaustion is failure, not a conformance or completion guarantee.

## Method and limitations

- Ran `benchmarking.grammar_headroom.audit_key_overlaps` against the existing
  5,223-schema loader and checked every schema SHA-256 against the earlier corpus.
- Traversed schema-bearing keywords, including definitions and conditional
  branches. Excluded example/default payloads. This is a syntactic policy screen:
  it does not prove reachability or account for `propertyNames` excluding overlap.
- Checked pairs within each explicit `patternProperties` object and declared
  `properties` at that same schema location. Did not flatten references, composed
  objects or conditional ancestors; cross-location effective overlap needs a
  separate compiler analysis. Thus "pass" means this local screen passes.
- Used interegular 0.3.3 for supported regex intersections, anchored literal-prefix
  proofs for obvious disjointness, and Node for all overlap witnesses and exact
  declared-key matches. Patterns use search semantics, not implicit full matching.
- Long regexes and per-pair analysis exceeding two seconds remain unknown. These
  are audit limits, NOT compiler acceptance limits. Final run has no unresolved
  schema classification: remaining unknown pairs occur only in schemas already
  rejected by another proven pair. This does not establish full regex support.
- Complex covers 888 of 936 listed files; Escape uses cached `model_schema`, not
  additional `verify_schema`; Custom is absent. ExtractBench counts schema templates.
- Reproduce with `PYTHONPATH=/tmp/json-key-audit-deps .venv-structured-gen/bin/python
  -m benchmarking.grammar_headroom.audit_key_overlaps` after installing the pinned
  interegular dependency in that temporary directory. No production dependency changed.
