# Draft 6 and 7 bundled static resources

The compiler now resolves nested `$id` resources, relative/absolute references,
and resource-scoped plain-name identifier fragments in Drafts 6 and 7. It shares
the modern URI registry while preserving the legacy rule that an `$id` sibling
of `$ref` does not change that reference's scope. Original schemas are retained.

For example, a reference to `sub/child.json#same` can resolve differently from
`#same` in the enclosing resource. A pointer into an embedded resource retains
that resource's scope for subsequent local references. Recursive child references
to `#` use the child resource's root, not the enclosing document root.

Compilation reports missing bundled resources as `MISSING_DEPENDENCY`, duplicate
resource identities as `INVALID_SCHEMA`, and unsupported nonlocal nonempty
identifier fragments as `UNSUPPORTED_DIALECT`. It does not fetch the network.
Legacy `$defs` and instance-valued annotation payloads do not declare anchors.
Explicit pointers can still reach schema-valued extension locations.

Evidence: 30 focused tests pass across legacy resources/anchors, Draft 6/7
adapters, legacy tuples and modern resources. Tests include independent original
draft validators, satisfying and violating instances, and native recursive
generation. The broader regression and original-corpus audit are separate gates.

Draft 4 resource-ID support and external dependency packaging remain distinct
work items; this change does not claim to complete either.
