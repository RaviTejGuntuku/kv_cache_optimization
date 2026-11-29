# Task44 — visualization geometry and events

Source: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-44.schema.json`, Draft07. The native program supplies all nine root keys and calls native array/object subqueries followed by manually authored checks in `manual_lmql_checks_c.py`. Root extras remain open. No schema compiler/interpreter, custom masks, repair or retry occurs.

| Requirement family | Encoding |
|---|---|
| All root collections/configuration required | Literal scaffold and native container types |
| Empty arrays legal, arbitrary lengths | Native JSON arrays; no invented minima |
| RGB/RGBA integer channels0–255 | Completed-value channel bounds |
| Area four-point array and rectangular-area constant | _44_area exact length/type checks |
| Building bounds/rooms/floors/color/type/visibility | _44_building nested required/types/bounds |
| Configuration version plus optional nonnegative times | _44_configuration |
| Decoration/node vectors, scale and target-scale bounds | Explicit nested record checks |
| Decoration opacity required but unconstrained | Presence required; its value is unrestricted |
| Event base type/nanoseconds and each conditional subtype | _44_event, including optional node-color color |
| Unknown event/link type strings | Only unconditional base assertions apply |
| Series conditional records and axes | _44_series evaluates every applicable conditional |
| Missing series type | All three conditions match: their required fields and property assertions intersect |
| Present nonstring/unknown series type | No global type assertion exists; all unmatched conditional fields are open extras |
| Logical link nonnegative id/diameter, node arrays | _44_link exact branch checks |
| Open objects at every level | Only known applicable properties checked; extras unrestricted |

JSON syntax, root structure/container types and canonical key uniqueness receive native prefix constraints. Geometry, numeric bounds and conditionals use **completed-field terminal enforcement**. An invalid field raises `ManualConstraintDeadEnd`, saves raw partial and counts as a failed attempt; no retry occurs. Canonical root order/spelling preserves all allowed decoded data.

CPU native valid root scaffold and invalid configuration fixtures passed; invalid completion propagates as `constraint_failure`. Independent original-validator probes cover series missing-type intersection, nonstring/unknown series type, unknown event/link types, optional color presence, channel bounds, unconstrained required opacity and logical-link bounds. No GPU or generated-accuracy measurement.


Child calls use the standard native SDK with full current PREFIX, same model, output_writer and max_len. The parent emits returned suffixes once. Post-migration terminal-control CPU fixtures pin child values through native fixture queries, retain all handwritten checks, and verify positive output plus explicit failed attempts with nonempty raw partials. Native JSON primitives have separate shared tests; fixture narrowing is absent from saved generation programs.
