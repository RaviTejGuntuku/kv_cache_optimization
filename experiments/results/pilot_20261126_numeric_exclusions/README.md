# Finite numeric exclusions: CPU correctness checkpoint

Compiler parent: `dda73483a7783c536991c50a6f890aaad952c292`. The audit records the tested compiler binary hash. Artifact format remains v30; runtime code is unchanged.

- Final full regression: **398 tests passed**, 219.623 seconds (`regression.log`).
- Sanitized focused regression: **7 tests passed**, 3.852 seconds (`sanitized.log`).
- Targeted policy audit: **23/26 compile**, three explicit construction-unavailable errors (`policy-audit.json`). This small audit is not a certification of the whole supported subset.
- HTTP manual-answer smoke: excluded `1.0` rejected with `MODEL_OUTPUT_INVALID`; permitted `1.5` succeeded. These were independent sessions, not retries (`http-smoke.json`).

Tests cover exact decimal aliases, finite-profile language comparison with an independent validator, canonical uniqueness capacity, large exact integers, empty domains, mixed types, and clean rejection of unprofiled primitive numeric exclusions. Subtraction happens at compilation; runtime uses the resulting DFA.

The earlier 397-test run precedes the final unprofiled guard and is retained for provenance. No GPU run or fresh 30-task preflight was performed for this checkpoint. No baseline superiority or expanded benchmark coverage is inferred from these tests.
