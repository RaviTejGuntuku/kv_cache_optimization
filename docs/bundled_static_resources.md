# Bundled static resources

Modern static resolution now indexes embedded `$id` resources, resource-scoped `$anchor` names and schema-valued locations. Relative resource URIs resolve against the enclosing resource identifier, not the physical JSON Pointer path. Absolute references to bundled resources and root URI aliases work without network access. Unknown resources return `MISSING_DEPENDENCY`; duplicate resource identifiers, invalid anchors/URI escapes and nonempty modern identifier fragments return `INVALID_SCHEMA`.

An explicit JSON Pointer may cross into an embedded resource. Subsequent references use the target’s resource scope. References return canonical source locations, so recursion detection and procedure construction retain shared identity. Modern reference-sibling expansion resolves each target in its original context; generated conjunction paths cannot accidentally acquire another resource’s scope. Annotation and instance payloads remain opaque unless explicitly targeted as schemas.

Resources must be bundled into the input schema (for example in `$defs`). The unchanged source schema in the artifact and source hash in experiment manifests cover that bundle. There is no network fetch and no new external-registry CLI/API in this slice. Legacy Draft4/6/7 resource-boundary adapters remain separate work; their existing named-identifier rules are retained.

URI syntax resolution uses Uri 4.4.0; the compiler’s schema/resource graph and lowering remain project code. The dependency is recorded in the compiler library, build instructions and GPU setup script. This avoids inventing URI path normalization rules.

Thirty-six focused resource/reference/anchor/closure/legacy-tuple tests passed. Coverage includes relative parent paths, absolute aliases, equal anchor names in different resources, pointers entering child resources, recursive embedded resources, missing bundles, duplicate IDs, malformed IDs and source-context preservation during sibling expansion. Full regression and unchanged-source corpus audit follow this checkpoint.
