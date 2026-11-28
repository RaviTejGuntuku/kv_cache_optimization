# Benchmark dialect decision — November 27, 2026

The user selected **Draft 2020-12 semantics for every benchmark schema**, irrespective
of its declared dialect. This supersedes exclusion based solely on `$schema`.

## Import contract

1. Preserve the source schema, source hash, and original declarations.
2. Set `$schema` to Draft 2020-12 at schema locations. Do not alter literal values
   in `const`, `enum`, `default`, or examples, or properties named `$schema`.
3. Do not convert assertions to preserve old meanings. For example, old array-form
   `items` and boolean `exclusiveMinimum` remain invalid 2020-12 syntax. `$ref`
   siblings apply under 2020-12. Legacy-only keywords do not acquire legacy semantics.
4. Meta-validate and re-score saved example instances against the effective schema.
   Keep invalid schemas and unavailable reference oracles visible in the audit.
5. Give the same effective schema to every compiler/generator and the validation
   oracle. Any externally bundled schema must undergo the same import policy.
6. Label results as 2020-12 reinterpretation, not source-dialect conformance.

`implementation/draft202012_import.py` implements the import for known schema
locations. The frozen replay manifest carries original and effective schemas and
is verified by `implementation.task_manifest`. It prevents the historical compiler
adapters or validator dialect dispatch from choosing an older draft for these inputs.
This does not change the standalone compiler's legacy CLI behavior.

## Original headroom44 audit

Run `python -m experiments.analysis.reinterpret_headroom44` from the repository root.
The output is `experiments/specs/headroom44_202012/`:

| Check | Result |
|---|---:|
| Original schemas considered | 44 |
| Valid schemas under effective Draft 2020-12 | 44 |
| Have a saved satisfying reference under those semantics | 44 |
| Changed saved instance/probe labels | 0 |
| Previously excluded only for dialect, now restored to the pool | 29 |

This is schema/oracle eligibility, **not compiler acceptance or GPU generation**.
Zero changed example labels is not a proof of equivalence across dialects for all
instances. No GPU replay has been run under this new manifest. The completed
72-task comparison remains frozen and does not gain these cases retroactively.

The full cached corpus has not yet been re-audited under this superseding policy;
old dialect-filtered coverage denominators must not be presented as current ones.

Normative references: [2020-12 release notes](https://json-schema.org/draft/2020-12/release-notes)
and [Draft 6 changes](https://json-schema.org/draft-06/json-schema-release-notes).
