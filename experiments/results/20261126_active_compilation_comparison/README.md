# Active-corpus compilation acceptance comparison

Population: all2,391 rows in `docs/draft202012_support_profile.json`, including
feature-screen exclusions. Original schema hashes are checked against the cached
sources. This is larger than the previous2,208-row candidate/certificate audit.
No model calls, GPU use, schema rewriting, or compilation timeouts.

Each system writes and flushes one result per completed schema. A missing result
means unfinished, not rejected. Do not count a running log as a final result.

- `ours`: native compilation with8,192 output bytes,16 significant digits,
  decimal orders[-12,12], and the existing recursion limit. Prior successful
  frozen-v34 results are explicitly marked and reused; prior errors, unfinished
  cases and newly included schemas are compiled with the updated binary.
- `xgrammar-translation`: XGrammar0.2.8 schema-to-grammar conversion, strict_mode
  false, fixed property order. This is acceptance before token-mask preparation.
- `xgrammar`: additionally performs tokenizer-specific compilation. This is a
  separate ongoing run; do not substitute translation success for its results.
- `llguidance`: llguidance1.9.1 translation plus tokenizer-specific matcher
  construction, lenient=false, coerce_one_of=false. No tokens are generated.

Tokenizers use the cached Qwen3-4B tokenizer. Versions and hashes are in metadata.
XGrammar warnings are retained in the translation log; successful translation
can still drop constraints. llguidance strict defaults also reject some formats
that our annotation profile accepts. These are operational-default acceptance
comparisons, not equal enforced-language claims or isolated latency benchmarks.
Our declared generation limits are another difference from baseline acceptance.

Completed baseline passes:

| Suite | Active rows | XGrammar schema-to-grammar accepted | llguidance constructed |
|---|---:|---:|---:|
| ExtractBench | 5 | 5 | 5 |
| JSONSchemaBench test | 1,382 | 1,378 | 1,302 |
| SchemaBench Complex | 229 | 222 | 166 |
| SchemaBench Escape | 215 | 210 | 133 |
| Benchson | 60 | 59 | 60 |
| mdonigian | 500 | 497 | 344 |
| Total | 2,391 | 2,371 | 2,010 |

Native compilation and XGrammar tokenizer-specific preparation remain ongoing.
No final acceptance disparity is claimed until paired results are complete.
