# Revision 2: continuous output, broader schema coverage

Prepared October 14, 2026. No new GPU session has been started.

- Fixed model and dataset revisions retained from the pilot.
- `cohort-v2.json`: 71 predetermined JSONSchemaBench schemas: 40 short,
  25 medium, six long; SHA256 selection, no selection by generation outcome.
- `max_new_tokens: null`. Generate until EOS while physically bounding retained
  KV for random/H2O. Absolute RoPE positions advance after eviction.
- Full KV is the growing, no-eviction reference. MAX_CTX remains a **budget
  reference**, not a cumulative generation limit. Full prefill remains unbounded
  by the decode cap; first output logits use the full prefill.
- Native positional limit and wall-clock interruptions are unscorable and must
  be counted separately from grammar failures. Each case receives 180 seconds;
  this is a fairness/time-budget censor, not a token limit. Report completion
  rates alongside accuracy to avoid hiding long or looping outputs.
- First pass: full KV + random 2K + H2O 2K for each task; alternate policy order.
  Later passes expand to 4K, 6K, 8K, 12K. This prioritizes schema coverage over
  completing a full matrix on four tasks. Only actually matched cells support
  paired claims. All 71 tasks/all cells are not promised in one hour.
- Session proposal: Qwen3-4B, H100 80GB, 60 minutes GPU session including setup,
  with final local delivery within 75 minutes. Last session rate was $2.89/hour;
  verify the new offer before starting. Guard stays enabled.

## Formal-language instrumentation

Local-only dependency: `pip install xgrammar==0.2.8` in `.venv-grammar`.
Use `analyze --schema-grammar`, or run `schema_grammar <analysis/latest.json>`
on an already verified export. Raw measurements are never modified.

The viewer now exposes task-specific schema-derived EBNF, first rejected
character where matching is available, and every final validator error with its
schema path. Compiler mode is `strict_mode=False, any_order=False`.

**This is not an exact arbitrary-JSON-Schema-to-CFG compiler.** Ordered objects,
relaxed overlapping oneOf, and ignored combinations of string constraints can
make compiler membership differ from schema validity. One pilot schema emits
EBNF but cannot initialize XGrammar's matcher. All limitations are displayed.
The authoritative formal contract is a guarded grammar:

    document ::= JSON_value WHERE JSONSchema(schema, JSON_value) = valid

Its guards use the task's declared draft and the pilot's format-annotation-off
policy. A semantic guard violation is a formal-contract failure; it must not be
misreported as a pure CFG parse failure. Exact pure-CFG studies require a verified
supported subset/compiler. Current text highlights remain JSON syntax derivations;
schema-specific derivation-span mapping is not yet implemented. Generation stays
unconstrained so the study can observe violations.

Compiler reference: https://xgrammar.mlc.ai/docs/latest/api/python/grammar.html
