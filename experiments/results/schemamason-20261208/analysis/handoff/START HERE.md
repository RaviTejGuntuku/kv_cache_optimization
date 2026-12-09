# SchemaMason results — December 8, 2026

Saved presentation results for all 960 cells: four models × four methods × 60 tasks. All nine ambiguous outputs are recorded as user-approved passes. Original measurements and scores are preserved.

1. **Validity - All Four Models.png** — headline comparison.
2. **Results.md** — all 16 model/method groups and totals.
3. **Figures/** — PNG/SVG figures, task latency charts, means/medians and bottlenecks.
4. **All 960 Results.csv** — full adjudicated table, including failures.
5. **Reviewed Verdicts.json** — source-backed reviews and explicit user overrides.
6. **AOT Context Overflow Fix.md** — cause, repair, eight-case evidence and limitations.
7. **Rejections and Semantic Failures.md** — why cases failed and what each rejection means.
8. **Performance Optimizations.md** — exact changes, tests and measured CPU improvement.
9. **Context Admission Regression/** — CPU certificates; not new GPU outputs.

Open **Open Results Website.webloc** for the local interactive dashboard: http://127.0.0.1:8771/schemamason-results#semantic . The server must be running; the figures and Markdown reports work offline.

All graphs describe the frozen GPU experiment, with the adjudication overlay. No later optimization speedup is implied. SchemaMason's current semantic pass rate is **147/240 (61.3%)** and schema conformance is **227/240 (94.6%)** of scheduled cells.

## Durable source locations

- Synced raw results: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-20261208/raw/`
- Derived analysis and per-cell details: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-20261208/analysis`
- Original automated report: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-20261208/analysis/original-automatic/`
- Run status and confirmed pod stops: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-runpod-status.md`
- Eight-case CPU admission check: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-context-admission-20261208`

All four experiment pods were confirmed stopped after syncing; no new GPU session was started for this handoff. Raw artifacts remain in the project rather than duplicating the large dataset onto the Desktop. This folder contains portable presentation exports and references to the raw evidence.

Latest CPU check: **Adversarial Termination Check.md** and **Adversarial Termination Evidence/**. All eight overflow configurations and the timeout configuration reject before selection; an admitted EOS-resistant control terminates.

Latest GPU result: **GPU Performance Pilot/** contains the 120-request paired experiment, means/medians, all observations, component timings and confirmed stop status. Mean latency decreased 2.6% including compilation and 4.8% with a precompiled schema; the primary task-median speedup missed the 5% full-rerun gate.
