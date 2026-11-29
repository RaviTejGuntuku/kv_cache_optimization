# Deferred dialect work and benchmark cases

User decision, 2026-11-26: focus the MVP and active corpus on Draft 2020-12.

- `schemas.jsonl.gz`: 2,832 archived schema payloads, each with benchmark identity,
  source locator, original schema hash and reason for exclusion.
- `manifest.jsonl`: the same archived identities and dispositions without payloads.
- `unfinished-draft4-resources.patch`: preserved, uncommitted Draft 4 resolver work
  from the interrupted implementation. It was removed from the active worktree;
  it is not completed or regression-certified implementation.

Existing committed adapters and their regression tests are preserved in the
repository as historical compatibility code. They are no longer MVP obligations.
Raw benchmark caches and historical reports were not moved: several suites share
Parquet/JSONL files, and moving those files would also remove retained cases.
Archival is a lossless corpus partition rather than deletion from shared sources.

To inspect an archived payload, open `schemas.jsonl.gz` with Python `gzip.open`
in text mode and parse each JSON line. `schema` contains the original decoded
schema; `metadata` contains its provenance. To reproduce the original loader,
call `schemas(include_archived=True)`. Any restoration into active scope must be
an explicit policy change, not an automatic compatibility fallback.

See [the scope audit](../../../docs/draft202012_scope_audit.md) for counts and
limitations. The audit script refuses to overwrite prior output or payloads.
