# Original headroom35: exclusive PII configuration

CPU diagnostic, **not model generation**. The complete original schema is unchanged and recorded in `experiments/specs/headroom35_exclusivity_probe.json`; instances and the illustrative task prompt are authored diagnostics. Source byte hash and canonical schema hash are both recorded. The oracle independently validates the full instances.

At `/parameters/pii/items`, the schema requires exactly one of `pojo` or `json`. All other required configuration fields are supplied in each probe.

| Probe | Oracle | Our generator reachability | XGrammar fixed-order mask | XGrammar any-order mask |
|---|---|---|---|---|
| `pojo` only | valid | reachable | permitted through EOS | permitted through EOS |
| `json` only | valid | reachable | permitted through EOS | permitted through EOS |
| both fields | invalid | unavailable choice | permitted through EOS | permitted through EOS |
| neither field | invalid | unavailable choice | permitted through EOS | permitted through EOS |

Strict llguidance rejects construction: `oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf`.

Our compiled runtime offers two explicit alternatives: require `json` and forbid `pojo`, or require `pojo` and forbid `json`. See `blocked_choice.json`. The scripted provider uses a validator to locate a matching choice; for the invalid documents it finds none and reports `MODEL_BACKEND_ERROR`. That code is a probe-adapter failure, not a newly implemented production error or a model failure. The two successful probes confirm both semantic alternatives remain reachable.

`mask_replay.json` records complete baseline wires and token counts, tokenizer/version hashes, and the real compiler/runtime hashes. Fixed-order replay reorders object keys according to the schema; it does not change the JSON value. The baseline acceptance check includes EOS. These four probes establish a concrete enforcement gap, not exhaustive conformance or a measured frequency of invalid model output.

Unconstrained decoding has no schema mask. It was not rerun with a model in this CPU diagnostic. A model-generation comparison is still required to measure how frequently each system produces these configurations correctly.

Reproduce:

```sh
.venv-structured-gen/bin/python -m implementation.compare_contract_masks --manifest experiments/specs/headroom35_exclusivity_probe.json --tokenizer implementation/build/tokenizers/qwen3-4b --output /tmp/headroom35-mask-replay.json
```
