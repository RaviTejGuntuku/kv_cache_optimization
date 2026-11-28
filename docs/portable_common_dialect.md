# Checked unversioned common profile, version 2

Unversioned official `/schema` URIs are accepted only after a recursive compatibility check. The profile admits shared assertions with the same instance semantics in Drafts 4, 6, 7, 2019-09 and 2020-12: non-integer primitive types and their nonempty unions; nonempty, duplicate-free enums; inclusive numeric bounds and multipleOf; string lengths and regular patterns; named/patterned/additional object rules and property counts; nonempty required lists; homogeneous schema-valued items, array lengths and uniqueness; and schema-valued not/allOf/anyOf/oneOf within the compiler’s ordinary composition policy.

This is not dialect guessing. Integer typing, exclusive bounds, tuple syntax, boolean child schemas, const, conditional/dependency keywords, newer applicators and references still require a version pin. Unsupported keywords are not silently reinterpreted. Enum uniqueness uses JSON-value equality, including equivalent numbers and object member orders, because older metaschemas require distinct entries. Metadata payloads remain opaque.

The artifact records `source_dialect_profile: portable-common-v2` and retains the unchanged original source schema. Internal normalization uses the proven common assertion meanings. Constructor eligibility and declared numeric/generation limits still apply independently; portability is not a promise that every combination has a constructor.

The earlier `portable-object-string-v1` artifact profile remains a historical checkpoint. Version2 extends its admitted syntax. Twenty-eight compatibility/resource/legacy tests passed, including original control11 and independently checked instances under all five validator families.
