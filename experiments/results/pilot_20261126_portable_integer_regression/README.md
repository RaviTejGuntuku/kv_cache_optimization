# Compiler regression checkpoint

Compiler code through `b3342f78`: 484 tests passed in 373.160 seconds.
Command: `.venv-structured-gen/bin/python -m unittest discover -s implementation/tests -q`.
The saved log is unmodified. This covers bundled static resources, the corrected
legacy missing-dependency diagnostic, portable-common-v2 and direct Draft 4
integer enums. It predates commits 05955301 and 52f261d0.

The unchanged original 44-schema audit in the sibling
`pilot_20261126_headroom44_portable_integer` directory accepts 32/44 overall and
17/29 historical constrained-decoder failures. No GPU/model run was performed.
