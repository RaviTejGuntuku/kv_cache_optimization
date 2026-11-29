# Whole-schema compiler pilot after internal-anchor support

Same 25 unchanged schemas and construction limits as the v31 baseline pilot. Now 23 compile; two still explicitly reject Draft-04 identifier handling. SchemaBench-Escape-local 366, hash 00ce87fc043f3934f6960cb093e5c1bb5893c7135c401f36a814eab40888758c, changes from an internal-anchor construction error to compiled. This is not a runtime generation result or representative coverage estimate.

Compiler binary identity is in metadata.json. Its source commit identifies the base revision; the internal-anchor source changes were uncommitted during this run and are preserved in the commit containing this report. No source schema was repaired or rewritten.

Focused regex/boundary tests: 21 passed. After adding further anchor cases, two final oracle/syntax tests passed. These are targeted checks; the previous 419-test full regression predates this change. Matching and key-filter tests exercise shared language construction. Full GPU results remain pending.
