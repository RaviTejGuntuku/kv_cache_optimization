# Task 32 — Recommended Sequence

Handwritten source: `benchmark-stress-32.lmql`; exact constants: `benchmark-stress-32.patterns.json`; decoded checks: `manual_lmql_case32.py`.

All objects are closed and all their declared properties are required, so the program emits those keys in canonical order. It generates at least three years and retains arbitrarily many years; every year emits fall/winter/summer. Each courseList can be empty, contain regular/elective objects, or contain an or-list of at least two simple course objects. No extra depth/length caps are added. The benchmark's common token/time budgets remain.

Regular and elective objects have disjoint code languages: the elective code is empty or a single LF (the original Python `$` semantics); the regular code matches four Unicode word characters, one whitespace character and three Unicode digits, optionally followed by a final LF. The program checks the decoded code to select the corresponding isElective/electiveType requirements. It preserves both permitted newline spellings as decoded values, not merely the intuitive empty/false forms. Or-lists are arrays and are disjoint from both object alternatives.

Canonical native JSON strings retain all string values. Decoded Python checks implement the original unanchored `\w+`, URL prefix and anchored Unicode-digit credits requirements. Using raw Unicode `\w` token masks would lose valid Qwen representations, so those requirements are explicitly completed-value checks. A failure raises ManualConstraintDeadEnd and ends the first attempt without retry. Local syntax/enum/array bounds remain native prefix/control constraints.

CPU checks exercise original native constraints intersected with test-only route restrictions: minimum years, empty semesters, regular courses, elective newline values, or-list minimum two, and Unicode program/credit/course strings. These are interface tests, not 8B accuracy measurements. Per-scalar positive/negative checks and original independent schema validation provide further evidence; they are not an exhaustive equivalence proof.
