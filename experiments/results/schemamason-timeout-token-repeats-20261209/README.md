# Historical timeout: token-policy follow-up

Task: B-kb_859_Normalized, pinned Mistral-7B-Instruct-v0.3.

Historical GPU result: request_deadline at 300.116 seconds generation; 253 calls, 252 completed answers. Prefill 86.165 seconds, decode 179.137 seconds, masking 28.432 seconds. This is not evidence of an infinite loop.

The completed final-token CPU admission audit rejects this request with max_hole_tokens=4096 including EOS, headroom=8, context=32768. Certificate version preserved-local-context-v8-token-policy estimates 300314764 maximum holes and 207543875633962759702379 required context tokens. This is a conservative bound, not a measured need or proof of unsatisfiability. All eight historical context-exhaustion configurations also reject in that audit.

Five fresh CPU preparation/admission repetitions started; raw certificates and durations go in raw/, progress in run.log. These are not GPU inference or latency trials. GPU repetitions of this configuration are blocked by admission; bypassing it would invalidate the intended completion contract. No GPU provisioned for this follow-up.

Next: audit structural expansion and dynamic prompt upper bounds, then run five real-model repetitions for admitted configurations, recording compile-inclusive and prepared-schema latency separately and preserving every outcome. Broader correctness gates remain 3/7. Historical results and slides unchanged.
