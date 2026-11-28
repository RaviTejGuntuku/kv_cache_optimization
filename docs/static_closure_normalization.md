# Static evaluated-location closure

The compiler now represents `unevaluatedProperties` and `unevaluatedItems` as typed schema children. A normalization pass lowers exact local cases to existing constructors, with no runtime annotation tracker or new artifact version.

| Schema fragment | Exact local reduction | Examples |
|---|---|---|
| `properties: {id: {type: string}}, unevaluatedProperties: false` | `additionalProperties: false` | Accept `{"id":"a"}`; reject `{"id":"a","extra":true}` |
| Same properties, `unevaluatedProperties: {type: boolean}` | Boolean additional-property values | Accept `{"id":"a","extra":true}`; reject `{"extra":"a"}` |
| `prefixItems: [{type: string}], unevaluatedItems: false` | `items: false` | Accept `["a"]`; reject `["a",true]` |
| Same prefix, `unevaluatedItems: {type: boolean}` | Boolean tail items | Accept `["a",true,false]`; reject `["a","b"]` |

These fragments describe object or array instances respectively. Other instance types remain unaffected. Independent nested instance scopes can use the same reductions. Pattern-matched keys count as evaluated. A required but undeclared property does not count as evaluated merely because it is required.

When an explicit local `additionalProperties` or `items` already covers the remaining locations, the corresponding closure imposes no further assertion on successful instances. Omitting those keywords is different from explicitly supplying `true`: omitted keywords do not supply evaluated-location annotations.

## Scope and limitations

The reduction requires no adjacent `$ref`, `allOf`, `anyOf`, `oneOf`, conditional, or schema dependency. A reference to an independently closed schema can compile; closing over annotations contributed by adjacent branches remains unsupported. This is an implementation limitation, not a new policy restriction. Static closure over deterministic composed schemas remains future compiler work.

Array closure currently also requires no `contains`. Even `contains: true` produces evaluated-item information; the previous constant-predicate rewrite must not erase that information before closure has been resolved. The compiler now guards that rewrite. It does not replace an annotation-dependent closure with a stricter local closure or silently discard a permitted alternative.

These rules follow the annotation dependencies in [JSON Schema Draft 2020-12 Core, sections 11.2–11.3](https://json-schema.org/draft/2020-12/json-schema-core#section-11.2). They preserve the accepted instance language within the existing generation limits. Closure reduction itself adds linear traversal work at compilation and no new runtime work.

## Evidence

`implementation/tests/test_static_closure.py` compares native generation reachability with an independent Draft 2020-12 validator for valid and invalid values. It also checks explicit rejection of unresolved annotation-dependent scopes and reference/nested-instance behavior.

The same 26 authored policy probes now compile 17 examples, with 9 still unavailable. This is not benchmark coverage or whole-feature certification. Evidence: `experiments/results/pilot_20261126_static_closure/`. The frozen 30-task GPU suite is unchanged; this compiler revision has not run on GPU.
