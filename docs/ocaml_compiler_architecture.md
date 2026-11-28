# OCaml compiler structure

The compiler must use OCaml's type system for semantic representations. JSON is the input/output format, not the internal instruction language. This refactor preserves the v13 runtime format and existing supported languages; it does not add schema support.

## Implemented checkpoint

```mermaid
flowchart LR
    CLI[JSON input / CLI] --> Validate[Validate.structure]
    Validate --> Resolve[Resolve.local_refs]
    Resolve --> Decode[Schema.decode]
    Decode --> Normalize[Normalize.schema]
    Normalize --> Lower[Lower.compile]
    Lower --> Plan[Typed Plan.t]
    Plan --> Emit[Emit.plan]
    Emit --> Runtime[C++ runtime JSON artifact]
```

- `Plan.node` is a closed variant: finite domains, numbers, strings, regular strings, arrays, unique arrays, matching arrays, objects, unions, and conditional dispatch.
- Each constructor has its own payload record. Lowering and serialization use exhaustive pattern matching; no internal `"op"` lookup.
- `Nonempty.t` is abstract. Finite domains and dispatch/union branches cannot contain zero alternatives.
- `Plan.t` has a private record representation. `Plan.make` derives the minimum byte cost rather than letting callers assign it independently. This is not a proof that every payload is valid: array feasibility tables still come from lowering.
- Regular-language compilation returns a typed DFA record, not a JSON plan.
- Diagnostics use a closed variant; external error names are serialized at the boundary.
- `.mli` files expose pass entry points and hide implementation helpers. The CLI owns file access and output.
- `.ocamlformat` pins 0.29.0, default profile, matching the local Liveoak project.

## Typed schema front end

`Schema.t` distinguishes `True`, `False`, and assertion records. JSON instance types and applicator kinds are closed variants. Child schemas, property maps, dependencies, conditionals, optional bounds, and literals have separate typed fields. Missing `const`, `const: null`, `const: false`, and the false schema remain distinct.

`Schema.decode` checks the shapes of implemented assertions before lowering, including unreachable conditional branches. It reports paths through escaped JSON Pointers. `const`/`enum` members and annotations remain opaque instance data; a data member named `items` or `$dynamicRef` is not interpreted as a schema keyword.

`Normalize.schema` recursively removes duplicate enum alternatives and redundant integer alternatives when a type union already includes number. It preserves option order and every feasible value. It does not select witnesses, enumerate branch assignments, or discard alternatives for convenience.

`Lower.compile : string -> Schema.t -> Plan.t` reads typed fields and constructs residual schemas with record updates. It does not serialize residual schemas to JSON and decode them again. JSON retained in the AST is only original source for model-facing branch descriptions and instance-valued literals; the original source is not used for feasibility decisions.

The boundary passes `Validate` and `Resolve` still work on source JSON. Resolution precedes AST decoding because document-local JSON Pointers address the original document, including definitions and arbitrary pointer targets. This is an explicit boundary, not a JSON representation threaded through lowering. A richer resource-aware resolver with schema identities remains future work; current unsupported scope/recursion cases are still rejected.

Assertions retain keyword names for unsupported-feature diagnostics and keyword-presence distinctions. Their semantic payloads are typed. Source paths are currently passed by the traversals rather than stored on every AST node. Further splitting of the large lowering module into domain-specific passes can be incremental; it must not change supported languages silently.

## References and validation

Local reference: `CS378H_SIMPL/Liveoak`, especially `lib/frontend/ast.mli`, `lib/sema/typed_ast.ml`, `lib/sema/entrypoint.ml`, and `lib/ir/dast/dast.ml`. Adopt its separation of representations and explicit interfaces, without copying a larger compiler framework unnecessarily.

Real World OCaml: [variants](https://dev.realworldocaml.org/variants.html) and [records](https://dev.realworldocaml.org/records.html).

Checkpoint differential validation: all 38 schemas in the original 24-task suite and selected 14-task suite, at budgets 0, 32, and 4096 bytes: **114 identical parsed artifacts or diagnostics**, including exit statuses, compared with the pre-refactor v13 executable. The first typed-schema migration also passed all 117 existing compiler/runtime tests. Five additional regression tests cover opaque instance data, missing/null/false distinctions, normalization, malformed unreachable branches, and escaped diagnostic paths.

## Exact numeric source boundary

`Json.t` preserves decimal/exponent and large-integer lexemes explicitly instead of using binary floats. `Schema.numeric` stores normalized `Numeric_constraints.t` bounds and multiples using `Decimal.t`. Numeric keyword types and positive `multipleOf` are checked during decoding; exact contradictory intervals are rejected during lowering for numeric types. Numeric construction and token-mask enforcement remain pending, so nonempty numeric assertion schemas still return `CONSTRUCTION_UNAVAILABLE` rather than silently dropping constraints.

`source_schema` stays exact in the serialized compiler artifact. The C++ runtime validates its JSON syntax without numeric conversion, then omits that nonexecuting root metadata field before loading the executable plan. Runtime plan parameters still use their declared wire types. This is not a general arbitrary-precision numeric execution implementation.

Validation includes huge positive/negative exponents, precision-sensitive interval contradictions, static-reference resolution, metadata round trips, and positive tiny `multipleOf` values. All 131 Python regression tests and the OCaml arithmetic tests pass. The 114 comparisons over existing development schemas remain identical.

Document-local `$ref` nodes now permit nonasserting siblings (`$defs`, `definitions`, `$schema`, root `$id`/`$anchor`, and annotations). This supports the common root-reference-plus-definitions form without treating definitions as an intersection. Actual assertion siblings remain explicitly pending; unsupported dialects cannot be hidden by a reference. Four reference regression tests cover aliases, independent choices, pointer escapes, scope exclusions, composition checks, and root metadata.

## Exact numeric constructors (artifact v14)

`Numeric_constraints.t` stores exact decimal bounds; `Numeric_language.compile` lowers supported intervals into byte DFAs carried by the typed `Plan.Numeric_value` constructor. Supported additions: bounded and one-sided integer intervals (inclusive or exclusive decimal bounds), and real-number intervals bounded on one side by zero. Integer `multipleOf` is supported here only when every integer satisfies it, such as `0.5`; general multiples and nonzero real bounds remain explicit construction gaps. No interval is replaced by an enumerated list or a convenient witness.

Exponent spellings preserve value reachability under tight byte budgets: `1000` can be generated as `1e3`. Exact bound calculations happen in OCaml with Zarith. Runtime uses the compiled DFA and existing token/byte completion distances, with no SAT search or retry. Numeric constraints in the model packet are exact text to avoid C++ metadata rounding. Very large compact decimal exponents can still cause large AOT representations; a measured compilation resource policy remains open.

Validation: 141 Python regression tests, OCaml exact-arithmetic tests, and independent numeric membership checks spanning bounds, rounding, signs, exponents and byte budgets. Original-suite readiness increases to 6/19 generation schemas, with 12 pending constructors and one unsupported legacy dialect. T12 (original mdonigian eval-415) is the new radio-log case; compiler acceptance is not a live-model pass.

The numeric lowering pass now constructs `Regular_language.expr` directly (`Seq`, `Alt`, `Chars`, `Repeat`) and calls `compile_expr`. Only user-supplied regex syntax goes through the regex parser. This removes generated-text reparsing from the compiler pipeline; the byte-DFA artifact and runtime contract stay v14. Numeric membership/budget checks and all 143 local regression tests pass. The running GPU pilot remains on the preceding frozen v14 implementation.
