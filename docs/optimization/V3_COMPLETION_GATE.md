# V3 execution-budget gate

Requested 2026-11-30. Preserve the current short-independent-question GPU cohort
as v2; do not overwrite outputs or relabel a failed execution as a successful retry.
Semantic rescoring is a separate derived artifact, with raw scores retained.

Before starting the next GPU cohort:

1. Freeze all 60 existing task schemas and source contexts unchanged.
2. Select and record an explicit execution policy. Audit candidate per-value byte
   allowances 128, 256, 512 and 1024 with collection bounds unchanged. These are
   execution restrictions, not claims about the full language of the schema.
3. Require compilation, tokenizer linking and context admission for every target
   task on every intended model/tokenizer. Report refusals; do not remove tasks.
4. Run the actual production runtime and masks with the completion-resistant
   token selector on every task. Require schema-valid completion with no retries.
   An observation timeout, parsing failure or synthetic oversized context is not
   a passing test of completion in the model's real context window.
5. Test refusal below/at the certified context bound, before native generation,
   and valid completion above it. The admitted certificate must also fit the
   actual model context. Record token consumption and forced closing steps.
6. Check reference reachability under revised limits separately from admission:
   a small budget admitting a convenient witness must not silently eliminate the
   extraction answer. References are evaluation-only and never prompt inputs.
7. Freeze a new run identifier and implementation hashes only after these gates
   pass. Obtain any required new billed-session approval; no automatic GPU rerun.

Sampled adversarial tests are regression evidence, not a formal proof over all
permitted token trajectories. The intended invariant still requires completion
preserving masks, finite progress and globally feasible deterministic transitions.
No token/context argument supplies a wall-clock bound.

Known v2 defect under repair: the final native semantic response interpolates
legal multiline JSON into a line-delimited transport. Compact outside-string
whitespace in the transport value without reparsing numeric lexemes; retain the
original JSON text and original output byte count. Test this before the new sweep.
