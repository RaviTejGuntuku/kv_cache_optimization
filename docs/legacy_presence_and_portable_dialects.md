# Legacy presence rules and a portable unversioned fragment

Implemented 2026-11-26. Source schemas remain unchanged in artifacts and benchmark files.

Draft-07 `dependencies` now lowers to `dependentRequired` when each value is a list of required names, a schema containing only `required` plus descriptive metadata, an empty schema, or `true`. This preserves the rule: only the presence of the trigger activates the requirements. Required names and dependency maps are checked for duplicates and invalid shapes. Schema dependencies containing references or richer assertions still reject explicitly: they must not bypass reference/composition analysis.

The unversioned `http[s]://json-schema.org/schema[#]` URI has a narrow exception to the version-pin requirement. A checked object/string fragment has identical assertion semantics in Drafts4,6,7,2019-09 and2020-12: object/string types, recursively checked properties, nonempty required lists, boolean additionalProperties and enumerated descriptive metadata. No reference, integer type, tuple, conditional or other version-sensitive feature is admitted through this path. Unknown keywords outside the enumerated metadata also require a pin. This is not a guess that the source is Draft2020-12. The internal representation uses those equivalent semantics and records `source_dialect_profile: portable-object-string-v1`; the original source schema remains intact.

Original headroom control11 fits this fragment. Its valid and invalid instances are checked across all five draft validators and through the native generator. Instance-valued annotations are opaque. General unversioned schemas still require a version pin.

Tests: 16 Draft7/anchor/presence tests passed; the combined portable/Draft7 slice passed eight tests, including the original control11. Full44 compilation artifacts are in `experiments/results/pilot_20261126_headroom44_legacy_presence_portable`. These are CPU conformance/reachability checks, not new model-generation results.

The current unversioned profile is the expanded, cross-draft-checked `portable-common-v2`; see [portable common assertions](portable_common_dialect.md). The object/string profile above describes the earlier implementation checkpoint.
