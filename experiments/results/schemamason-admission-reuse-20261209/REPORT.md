# Prepared admission runtime optimization — December 9, 2026

Moved schema metadata traversal, renderer-envelope construction, context-plan lowering, tokenizer-profile validation, and the immutable artifact SHA256 prefix into schema preparation/disk load. Request text, chat framing, limits, per-hole bounds, rejection decisions and counters are still evaluated independently. SHA256 state is copied per request; certificate identities remain exactly equal to the previous implementation.

Preparation now reports `context_prepare_seconds`, included in total preparation/load timing. The prepared handle assumes its private artifact/schema and linked tokenizer remain unchanged, as required by its existing mask-table contract. Unsupported preserve-mode profiles continue to reject when that mode is requested; other generation modes remain usable.

## Local admission measurements

Six frozen pilot tasks × two pinned actual tokenizers × five alternating paired repetitions, after one unmeasured equality check. Artifacts use byte-reference compilation with the original 4096-byte completion policy. This isolates admission CPU cost on the Mac; it is not a GPU end-to-end measurement.

| Tokenizer | Mean before | Mean prepared | Median before | Median prepared | Mean added preparation |
|---|---:|---:|---:|---:|---:|
| Mistral-Nemo-Instruct-2407 | 180.42 ms | 0.50 ms | 184.38 ms | 0.48 ms | 187.23 ms |
| Mistral-7B-Instruct-v0.3 | 110.46 ms | 0.50 ms | 112.88 ms | 0.46 ms | 112.94 ms |

Baseline source: `aedd5f73c`. Every measured certificate, including its identity and all per-hole bounds, equals the frozen baseline. Six Nemo configurations admit; the same six Mistral-7B configurations reject just as before. No rejection is counted as a successful generation. Raw paired observations and source hashes are in `measurements.json`. An earlier envelope-only measurement is preserved separately.

## Correctness checks

70 targeted tests passed: resident and disk-loaded prepared handles; fresh versus reused envelopes; independent counters/certificate rows; Unicode and marker-containing source text; exact context boundary rejection before native/model execution; unchanged prompt tokens, masks, acknowledgments and outputs; EOS-resistant completion; short-context entry points. A new scripted regression initially supplied `0` to a JSON-array hole; correcting the fixture to `[]` resolved that test-only failure.

## Remaining work

Measure this change in a new matched GPU pilot before claiming end-to-end savings. Next runtime targets are local-hole setup and native/Python mask communication. The very conservative context bounds and universal termination proof are unchanged; broader completion gates remain 3/7. No new pod was created. The prior pilot pod was confirmed stopped at 00:25 Central. Original GPU data and scores remain unchanged.
