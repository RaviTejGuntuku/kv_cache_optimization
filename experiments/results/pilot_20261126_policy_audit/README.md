# Selected-policy implementation audit

`results.json` contains 26 authored isolated schemas, exact compiler responses,
limits, source revision and compiler hash. Fifteen examples compile; eleven
return CONSTRUCTION_UNAVAILABLE. This is not benchmark coverage and does not
certify entire features from a passing example. No GPU generation was performed.

The cases are drawn from docs/compiler_support_policy.md, including requirements
beyond the current primary/supplemental development manifests. The latter remain
frozen and their passing results are not reinterpreted as whole-compiler completion.
