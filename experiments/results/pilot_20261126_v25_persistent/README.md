# Frozen v25 persistent-runtime GPU checkpoint

Source commit: `3ac01fe16988ca52f8857796d9e9494ff89b526d`.
Snapshot: `/root/kv_cache_research/v25-3ac01fe1-snapshot`.
Archive SHA-256 verified on both hosts:
`f07f59dbb4a2dd64f77d921e6f774c2a6f3f23882e014a4762350c46d276e232`.

This source includes positional tuples, finite-conjunct filtering, required-tag
alternatives, and persistent generator/workbench sessions. Local verification:
273 Python regressions and OCaml tests passed. GPU results are not yet claimed.

Runner process **63945** is verified live. It waited for v24 runner 62422 to
finish, verified its complete 24-row conformance-only output, then started the
OCaml/C++ Release build. Next it runs focused Linux CPU tests before starting its
owned pinned Qwen3-8B backend and the unchanged primary 24-task suite. No model
answer retries or benchmark substitutions are introduced.

The same authorized RTX 4090 session (`hkxyslvwqschyg`, $0.89/hour plus storage)
continues with the lifecycle guard enabled. Its safety deadline was extended
through maintained tooling to **2026-11-26 11:30 UTC**. The runner terminates its
owned backend on completion or failure. Production serving integration remains
unfinished; this is a serial correctness experiment.

The local supplemental compile-only audit still accepts **14/25** schemas,
with five expected rejections and six unresolved target schemas. D15 now reports
its unsupported Draft-04 dialect explicitly; D19 reaches its unsupported
nonfinite matching constructor. No previously compiled case regressed, and no
new whole-schema acceptance is claimed from the tagged-alternative feature.
The raw compressed audit and concise summary preserve the original manifest's
expected outcomes rather than reclassifying these failures as successes.

The Linux Release build completed, followed by **69 passing focused CPU tests**
in 58.205 seconds. Build/test logs and `binary-identity.json` were synced to the
Mac before this report. The runner then started owned model backend **66774**.
These are CPU correctness results on the GPU host; learned generation is pending.
The native mask-server hash matches the v24 binary; the compiler and generator
hashes reflect the new frozen source.

A synced partial GPU artifact independently revalidates **T01–T14: 14/14
schema-valid generations**, zero observed invalid outputs. Its compiler/runtime
hashes match `binary-identity.json`. Later local deterministic-intersection
changes are not part of this frozen GPU run. The running process subsequently
reached T17; no complete-suite result is claimed yet. The Mac guard scheduler
remains loaded on its 300-second cadence with last exit code zero.

## Completed GPU result

The frozen persistent-runtime run completed all 24 original tasks. Raw results
and logs were synced before independent revalidation: **19/19 schema-valid
generations, zero invalid outputs, and 5/5 expected compiler errors**, with zero
retries and 2,108 model output tokens. Recorded compiler/runtime hashes match
the staged binary identities. Evidence: `full-conformance.json`,
`full-analysis.json`, `followup.log`, `hole-server.log`.

This preserves v24's conformance result. Plain and both XGrammar configurations
also achieved 19/19 in the same-policy baseline run; strict llguidance achieved
11/19. This suite alone does not establish an advantage over XGrammar. Local
CPU handoff timings are separate from GPU/serving throughput claims.

The runner completed normally and terminated its owned model backend. The pod
remains under the enabled lifecycle guard and 11:30 UTC safety deadline while
implementation work continues. Later local intersection normalization and prompt
metadata changes are outside this frozen GPU snapshot.

`serial-timing-comparison.json` records an exploratory comparison with v24:
summed document elapsed time was 1,357.56 s vs 1,138.94 s (about 16% lower).
Both used 317 holes and 2,108 generated tokens, and all terminal results match.
One T14 enum prompt has a reordered option list and the corresponding different
index answer; other handoffs match. Compiler revisions also differ. This single
comparison is not an isolated runtime ablation or production throughput claim.
Decoder-loop time includes masks/preparation as well as model work.
