# Token-budget completion contract

The public token-policy entry point is `PreparedSchema.prepare(..., max_hole_tokens=T, context_headroom_tokens=epsilon, measure_mass=False)`, followed by `generate_semantic`. T includes EOS. The policy is tied to the exact exported vocabulary and tokenizer identity and survives save/load. Legacy callers without this argument retain the byte-policy behavior needed to reproduce existing experiments; those results have not been relabeled as token-policy results.

## Admission invariant

For every reachable hole h, require:

    prompt_tokens(h) + reserved_answer_tokens(h) < context_window - epsilon

`prompt_tokens(h)` includes source/task instructions, chat framing, all previous questions and accepted answers, and acknowledgments. The admission plan takes maxima over exclusive alternatives, sums sequential steps, and multiplies bounded repetitions. It accounts for the initial source once. The answer allowance is at most T, including EOS.

For fully static, choice-free prompt plans, preparation of a request tokenizes complete framed prompt chunks with the actual tokenizer. It does not sum independently tokenized text fragments. Dynamic paths and choice acknowledgments still use audited tokenizer-specific conservative upper bounds. These are safe upper bounds, not claims that the exact longest concrete prompt was enumerated. Unsupported tokenizer/template profiles are rejected.

The strict comparison rejects equality. Headroom is a user-visible token count, not a byte conversion. Request admission occurs before a generation session starts. Runtime checks diagnose any disagreement with the admitted certificate rather than treating it as an ordinary expected context failure.

## Why the context inequality is necessary but not sufficient

A token budget alone permits a model to spend every token on whitespace or unfinished content. Each allowed token must preserve a conformant completion within the remaining allowance. The token count strictly decreases, EOS is reserved, and EOS is allowed only in a complete state. The schema execution plan must also have finitely many holes.

Regular scalar domains use tokenizer-specific native completion-distance tables. Local collection/optional-value constructors admit a candidate token only when its successor has a constructive byte-fallback suffix witness that fits the remaining *token* allowance, including EOS. This sufficient oracle can reject configurations that a more exact token search could accept. It does not change the schema predicates or count an invalid/truncated result as success. Some fieldwise complex distinct-array paths are explicitly rejected because their token completion proof is not implemented.

Bytes remain an internal representation. The internal wire envelope is derived from `(T - 1) * maximum_decoded_token_bytes`; it is not an independent user hole budget. Independent `max_value_bytes`/`max_key_bytes` parameters are rejected in token mode. Existing structural count/depth limits remain part of the declared execution configuration.

## What changed

Previously the answer allowance primarily followed a wire-byte bound, and local constructor masks preserved byte feasibility without reserving the newly requested token budget. The new explicit token policy caps scalar/menu/local-answer execution and admission consistently. Native local-answer events verify token IDs against the registered vocabulary and enforce the remaining-token continuation condition. Unsupported execution entry points reject token-policy handles instead of bypassing admission.

This is an implementation contract backed by tests, not a formal verification claim. Termination assumes the model/backend and each compiler/runtime operation make progress; it does not guarantee a wall-clock deadline under hardware/backend failure. Schema conformance does not imply factual/semantic accuracy. Changing from the historical byte policy can change permitted outputs near budget boundaries and needs a separate semantic evaluation.

## Validation and remaining scope

Evidence is in `experiments/results/schemamason-token-policy-20261209/`. CPU adversarial tests exercise the production runtime and masks, with whitespace/extension preferred and EOS resisted. Pinned Mistral-7B-Instruct-v0.3 tests cover a scalar and a collection at 32 tokens per hole, both terminating with valid JSON, plus strict context-boundary rejection. No GPU was used.

All 117 focused and regression tests passed (see `regressions.log`). The focused tests also cover differing tokenizers for the same JSON wire, completion across multiple merged tokens, output byte counts exceeding the token cap, EOS reservation, persisted policy, headroom rejection before generation, and accumulated multi-hole prompts.

This checkpoint does not establish full 60-task admission coverage, validate 4096-token compilation scalability, rerun the eight original failures under the new policy, or measure semantic accuracy/performance of this policy. Original benchmark results remain unchanged. Next coverage work should use the explicit token policy and pinned vocabulary for each model, retain all AOT refusals, and separate this cohort from historical byte-policy measurements.
