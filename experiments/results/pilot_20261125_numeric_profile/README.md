# Explicit numeric-profile checkpoint

- Compiler source: `4f1399c6`; GPU scorer updated before inference to `ee9ae81c`.
- Numeric profile: 16 significant digits; nonzero decimal orders −12…12.
- Model: Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Reasoning off; greedy generation; 2,048 total model tokens; no retries.
- Original schemas and requests; serial diagnostic adapter, not serving throughput.
- `frozen-readiness.json`: all 24 original tasks; 14/19 generation schemas compile,
  all five expected compiler failures match. `frozen-pilot.json` precedes the sweep.
- `invalidated-exploratory-readiness.json`: excluded from evidence because its
  executable changed during measurement.
- `t14-t19-8b-2048.json`: complete 10-row GPU pilot, raw artifacts synced to Mac
  before independent validation. `gpu-pilot.log` and `regression.log` accompany it.

| Task | Our schema / semantic result | Plain, XGrammar fixed, XGrammar any-order, llguidance |
|---|---|---|
| T14: water measurements | Pass / pass; 44 model tokens | All pass / pass; 88 tokens each |
| T19: accession batches | Terminal `MODEL_OUTPUT_INVALID`; 63 tokens | All pass / pass; 227 tokens each |

T19's model chose 2012 for the first batch's collection year (source: 1998), then
repeated `collection_year` in an additional-fields hole. The runtime rejected
the collision rather than returning an invalid document. This is a task failure,
not a win. Prompt-interface experiments are follow-up development ablations;
they do not replace this result. T14's lower model-token count does not establish
lower serving latency: repeated prefills and dynamic adapter preparation remain.

Our finite numeric domain is explicitly limited; baselines use their native
numeric support. All 73 numeric reference values across the 14 compiled tasks
fit this profile, but that does not imply unrestricted numeric coverage.
