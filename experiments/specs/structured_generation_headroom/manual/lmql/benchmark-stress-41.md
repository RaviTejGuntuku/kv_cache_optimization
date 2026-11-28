# Task 41 — handwritten native LMQL

Original: `../../../20261108__schema_stress_24/schemas/benchmark-stress-41.schema.json`.

| Assertion | Native encoding |
|---|---|
| Required root context/type/subject/issuer/date/metadata | Literal keys and model-selected native subqueries/scalars |
| type string or string array | Both disjoint branches, with empty and unlimited arrays |
| context items string or object | Native structural choices; open objects contain arbitrary native JSON |
| credentialSubject object or array of objects | Both disjoint alternatives, empty arrays/objects retained |
| issuer string or required id/name open object | Both alternatives, unlimited extras |
| Metadata proof and identityProof | Required scaffold; every method and identity enum retained; optional revocation, template and unknown extras remain selectable |
| Template closed object and URL prefix | Required keys, singleton type literal, native `https?://` prefix with arbitrary remaining string data |
| Attachments closed records | Required fileName/mimeType/data; zero or more records |
| Optional root/status/network fields | Every known optional field retains its own constraints; open extras use native arbitrary JSON |
| Formats/descriptions/examples | Nonasserting under the selected independent oracle policy |

Required-key order, whitespace and strings use canonical JSON spellings. Canonical keys make native duplicate/excluded-key membership exact across decoded names. Ordinary Unicode and controls are represented through the shared primitive's documented canonical lowercase Unicode escapes; this preserves decoded string values. No depth/array/property cap is imposed, and the program loads no schema or generation-time validator.

Pinned upstream compilation passed. A tiny-random-Qwen CPU fixture retained all saved constraints and intersected the selected route with singleton patterns. It generated empty context and subject values, the string type/issuer alternatives, DID proof and identity branches, and passed the original jsonschema validator without FormatChecker. Native scalar prefix probes caught and corrected a dropped DID continuation in the unfactored DNS-TXT/DNS-DID/DID enum; the constant now factors the shared prefix.

An earlier metadata→proof nested-macro path emitted unconstrained text after the method property in two CPU runs (including chunksize 1). Proof/revocation now use explicit control flow inside metadata, and the same original-constraint-intersected fixture passes. No library source was changed. More branch/extra-field fixtures are required before freezing the case; compilation and this finite check do not establish generated study accuracy.

Native query composition now uses ordinary async SDK calls with the complete current prefix, identical model, output writer and max_len propagated to each child. This avoids the reproduced upstream inline-macro nesting path; no native algorithm was patched. The positive CPU fixture passed again after this migration.
