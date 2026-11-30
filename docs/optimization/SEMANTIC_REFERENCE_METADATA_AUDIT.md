# Semantic map questions lose metadata across ancestor references

Read-only audit, 2026-11-29. Evidence: synced `20261129_original60_semantic_maps/evaluations/B-kb_{159,859}_Normalized.json`, including each original schema and actual generation trace. No production changes or GPU activity.

**Finding:** labels and annotations have different source-schema descriptions, but the actual map questions omit both descriptions. A concrete static-reference traversal defect explains that loss. It does not prove that restoring descriptions alone will correct the model's answers.

## Actual questions and responses

| Case / field | Source and schema evidence | Actual question / answer |
|---|---|---|
| B159 `/metadata/annotations` | Source separately identifies label `app=example-csi-driver` and annotation text “Example CSI driver for testing.” `metadata` references ObjectMeta, whose `annotations` property describes an unstructured metadata map. | `projected_description` is empty. Question asks for a complete source-supported mapping, with only object/string/maxProperties restrictions. Answer is `{"app":"example-csi-driver"}`: the label copied into annotations. Nine decoding steps; zero blocked argmax steps, removed mass sum≈2.23e-9. |
| B859 `/items/0/metadata/annotations` | Source separately identifies labels `app=my-app`, `environment=prod` and annotation text “Allows read access to pods in the default namespace”. Item schema references RoleBinding; its metadata references ObjectMeta. | Again no description or source_schema in the rendered map question. Answer is `{"app":"my-app","environment":"prod"}` with zero blocked argmax steps. The subsequent labels question gets the same mapping. |

The generic question contains the JSON path, so the model does receive the word `annotations`; it also receives the full original source. The missing information is the schema's explanatory metadata, not the entire field identity or source. Both source texts describe annotation **values** without explicitly spelling out their map key, so exact key grading remains a separate ambiguity. Copying the labels is nevertheless inconsistent with the source distinction.

## Exact loss mechanism

1. `implementation/run_semantic_tasks.py::property_schema(schema, pointer)` walks `properties` and array positions without following `$ref` at each ancestor.
2. For B159, `/metadata` returns `{"$ref":"#/definitions/...ObjectMeta"}`. At `annotations`, it looks for `properties` on that reference wrapper, finds none, and returns the default `True`.
3. For B859, traversal reaches the `items` array and then its referenced RoleBinding schema. At `metadata`, it already returns `True`; it never reaches the second reference to ObjectMeta.
4. `prompt_packet()` substitutes the native `schema_constraints` when source projection returns `True`. Those compact constraints accurately describe the value domain but contain no source description. They become `packet.schema_constraints.local`.
5. `semantic_question_lowering.py::lower_decision()` sees no packet description and applies `_deref(local, root)` only to that **already substituted leaf**. The leaf has no reference, so this fallback cannot reconstruct the lost ancestor traversal. The source schema also equals the native summary at this point, so no separate `source_schema` restriction survives.

The native MAP constructor is not responsible for deleting source annotations: the loss happens in Python schema-to-prompt projection. The problem predates MAP_VALUE and can affect other hole kinds below references. MAP_VALUE makes the gap particularly visible because its generic stem needs the field's semantics.

## Narrow proposed repair, pending approval

Add a metadata-only schema-path resolver in the semantic lowerer, reusing the existing `_deref`/`semantic_path` traversal pattern rather than constructing a new schema compiler. Resolve local static references **before each path segment and at the leaf**, including array items/prefixItems and escaped pointer components. Restore the resolved field description and source-local schema to the question; retain native constraints and native masks as the enforcement authority.

Important boundary cases:

- Preserve the original document as the reference-resolution root for its local references. A traversal node is not necessarily a new reference root.
- Preserve active conditional metadata: use the deepest applicable committed `/@schema` scope as the selected source view and traverse the remaining relative path. Do not revert to the unselected original branch. Track which schema document supplies each reference; do not blindly re-root every local `$ref` at the leaf or guess between conflicting definitions.
- Preserve description/title siblings on a reference wrapper as well as target annotations. Current `_deref` replaces the wrapper wholesale; directly copying it without this consideration would introduce another metadata loss. Do not claim that metadata merging implements assertion conjunction.
- Guard repeated references during one dereference chain. Do not unfold a recursive schema indefinitely; path traversal itself is finite.
- No remote fetches, reference answers, task-ID exceptions, or changes to native eligibility/masks are needed.

The existing `benchmarking/grammar_headroom/structured_generation_protocol.py::resolve` correctly handles local JSON Pointers, including list-valued pointer positions. It is a small reusable resolution primitive, but importing the whole experiment protocol is unnecessary. Neither it nor the current leaf-only `_deref` by itself handles active branch scope and annotation siblings.

## CPU checks before a separately declared experiment

1. Re-render the saved B159/B859 requests from their saved schemas and assert distinct, nonempty annotations/labels descriptions. Do not call the model or use expected outputs.
2. Test ancestor reference chains through array items, escaped property names, reference-wrapper description siblings, and a selected conditional branch with local references.
3. Assert native mask decision/constructor bytes remain unchanged while projected metadata changes. Test unresolved references fail conservatively in metadata lookup without manufacturing a description.
4. Record affected prompt kinds beyond maps. This repair would be a **reference-metadata intervention**, not a map-only ablation.

Restoring available schema information is justified even if accuracy does not improve. The present evidence establishes the metadata defect and an unblocked wrong choice, not causal certainty about semantic recovery.
