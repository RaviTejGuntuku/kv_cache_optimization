# Matching requirements over record fields (artifact v28)

The compiler supports a `contains` predicate testing one required object field
against a finite set of strings. Other fields can have nonfinite supported domains.
For example:

```json
{
  "type": "array",
  "items": {
    "type": "object",
    "properties": {"kind": {"type": "string"}, "text": {"type": "string"}},
    "required": ["kind", "text"],
    "additionalProperties": false
  },
  "contains": {"properties": {"kind": {"enum": ["primary", "fallback"]}}},
  "minContains": 1,
  "maxContains": 1
}
```

`[{"kind":"primary","text":"Summary"},{"kind":"other","text":"Notes"}]`
is valid. An all-`other` array or an array with two matching records is invalid.
The guard need not repeat `required`: the item schema already requires `kind`.

## Compilation and execution

The typed plan records whether the predicate applies to the whole value or a named
required field. The compiler constructs exact matching and nonmatching field
languages, then copies the surrounding object plan with the restricted field plan.
Other fields, additional-property rules and their semantic alternatives remain.
The existing array planner computes count feasibility and byte reservations using
the complete restricted item costs. It retains all feasible counts and orderings.

Runtime uses the existing count/partition choices and executes the selected item
plan. There is no runtime predicate solver, post-generation repair or retry.
Prompts explicitly identify the matching field and string set. Matching metadata
is descriptive; conformance is enforced by the compiled child plans.
Artifact v28 is required on both sides; older runtimes reject the version.

## Current boundary

The matching field must be required by the item schema (declared fields and required
undeclared keys are supported). The predicate may contain its object type, one
property test, that field's required assertion, and annotations. Its field test must
reduce to finite strings. Optional controllers, multi-field guards, interacting
presence dependencies, recursive item references not lowered to plain objects, and
uniqueness combined with these nonfinite matching records remain explicit unsupported
cases. This does not claim the entire target matching-predicate policy is complete.

## Corpus evidence

D12's unchanged `/properties/document/properties/core_fields` subschema requires a
record named `institution_id` or `institution_key`. Saved native fixture probes
accept valid field lists, including two matching items when no `maxContains` is
present. Lists lacking a match are unreachable/rejected. A fixture-steering
`MODEL_BACKEND_ERROR` means the requested fixture has no offered choice; it is not
an invalid completed document.

The whole D12 schema still rejects its undefined Draft-07 identifier fragments.
These extracted-subschema probes do not increase whole-schema benchmark acceptance,
and are not learned-generation results. See [CPU evidence](../experiments/results/pilot_20261126_record_contains/).
