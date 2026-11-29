# CPU termination-refusing baseline diagnostic

Uses the pinned local Qwen3-8B tokenizer at revision
`b968826d9c46dd6066d109eabc6255188de91218`. No model weights or GPU.
The exact library versions and tokenizer hash are in each result file.

## Scope and limits

XGrammar uses `strict_mode=False`, `any_order=False`, one compiler thread and no
compiler cache. llguidance uses `lenient=false`, `coerce_one_of=false`. Library
warnings and compiler rejections are preserved. All schemas are unchanged.

The seeded selector samples uniformly among allowed nonterminating token IDs.
It refuses EOS and tokens that complete a root JSON string/object/array, including
multi-character tokens; escaped quotes, partial UTF-8 and nested closures do not
count as root completion. Numeric/literal values require EOS. When no allowed
nonterminating token exists, the controller chooses EOS if legal, otherwise the
lowest-ID allowed token. There is no retry, truncation, output repair or forced
illegal EOS at the budget boundary. The final EOS is consumed by the matcher.

This is **whole-document refusal**, whereas our native runtime exposes separate
holes. Matching the random seed does not match semantic choices or prefixes.
It is a robustness diagnostic, not a proof or learned-model quality experiment.

Per-schema baseline cap is the native completion certificate's maximum document
bytes + one EOS, using byte-fallback vocabulary. This permits tokenization of any
native-bounded document with single-byte tokens; it does not impose native local
byte/item/property limits inside baseline masks. Consequently the generation
languages differ for schemas without explicit bounds. Exhaustions demonstrate
lack of budget-aware forced completion under this setup, not baseline schema
unsoundness. Do not present these totals as an equal-domain performance comparison.

Native run reference: `../cpu_adversarial_feedback/value-suite.json`. Its per-hole
allowances and derived construction limits are different work accounting; list
both policies wherever this comparison is reported. CPU timing includes mask
inspection, Python/tokenization and trace overhead; no inference performance claim.

## Reproduce

```sh
.venv-structured-gen/bin/python -m implementation.adversarial_baselines \
 --tasks experiments/specs/adversarial_feedback/tasks.json \
 --tokenizer "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218" \
 --certificates experiments/results/cpu_adversarial_feedback/value-suite.json \
 --output experiments/results/cpu_adversarial_baselines/value-suite.json --seeds 3
```

The pilot used `--ids string matching --seeds 1`; full runs are separately stored.
Independent validation reports malformed JSON, schema errors and budget exhaustion
separately. A parseable valid prefix at cap is still exhaustion without the
protocol's completion signal. A compile rejection is one schema-level row, not
three fake generated attempts.

## Completed findings

Installed versions: XGrammar 0.2.8, llguidance 1.9.1, Transformers 4.57.1.
Twenty authored schemas; three seeds for every accepted schema.

| System | Valid completion | Invalid output | Budget exhaustion | Schema-level compiler rejection |
|---|---:|---:|---:|---:|
| XGrammar | 27 | 3 | 30 | 0 |
| llguidance | 27 | 0 | 24 | 3 |

llguidance rejects `unique` (uniqueItems), `matching` (contains/minContains/
maxContains/uniqueItems), and `conditional` (if/then). Those three rejection rows
are not generated attempts; llguidance produced 51 attempts on 17 schemas.

XGrammar's three invalid outputs are on `decimal_multiple`:
`1.048764`, `0.417776`, `0.152449`. All violate `multipleOf: 0.25` under the
original schema's inclusive [0,2] range. Its compiler emitted an stderr warning
that multipleOf is ignored for type:number. That C++ warning is observed in the
run log/tool output; `warnings` in JSON records only binding-exposed warnings.
Independent Fraction-based validation preserves this as invalid output.

These invalid outputs constitute a concrete conformance failure. Budget
exhaustions are a separate robustness observation under the declared policies,
not evidence of schema-invalid completed output. Compare with the native
60/60 completions only alongside the interface/domain/budget qualifications above.
