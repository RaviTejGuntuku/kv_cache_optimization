# Why Qwen3-8B stress-43 took 58 minutes

Analyzed locally on 2026-11-28. Source: the SHA-verified Vista result
`experiments/results/20261128T051215Z__headroom_unlimited_vista_full_1176025/attempts/55b7ba22afa993a7eb8ad56d.json`.
This is the old `vista-unlimited-concise-v1` protocol, **not** the new sequential
conversation. It is not a fresh paired comparison against XGrammar/llguidance.

## Task and provenance

SchemaBench Complex record `SwissOpenEM_Ingestor_oscem_schemas.schema.json`, titled
`oscem-schemas`, describes electron-microscopy dataset metadata: acquisition,
instrument, organizational information, and sample/molecules. Imported source
declares Draft 2019-09; this experiment explicitly uses an effective Draft 2020-12
schema. Both full schemas and their hashes are retained in the raw record.

The task was the frozen witness instruction: produce any validating instance,
reason about requirements, and return JSON. There was **no scientific source
document** supplying the number of funders/molecules or an actual protein sequence.
This result measures schema validity and execution behavior, not scientific truth.

## Mechanism of the long run

1. The model chose two authors, **42 funders**, and **42 molecules**. The schema's
   corresponding arrays do not specify `maxItems`; runtime offered counts feasible
   under the retained document-byte allowance. The choices were not task facts.
2. It answered 686 holes: 395 VALUE, 180 PRESENCE, 108 CHOICE, and three COUNT.
   It included optional fields on 99 of the 180 presence decisions.
3. `/sample/molecule/0/sequence` is a required string without a schema length cap.
   Its description requests the full sample sequence. It emitted **21,525
   characters**: `MKQRYTSPNV` repeated 2,152 times, followed by `MKQRY`.
4. That one response used **15,070 tokens** including EOS, 88.3% of all answer
   tokens, and took **1,227.6 seconds (20.5 minutes)**. Its allowed value bytes
   were 21,527, exactly the string plus JSON quotation marks.
5. The remaining holes completed largely with small values; many late strings were
   empty. The whole document reached **32,768 bytes**, the configured limit, and
   passed independent validation. Bounded completion is not natural model stopping.

Relevant original constraints (excerpt, not a replacement schema):

```json
{
  "sequence": {
    "description": "Full sequence of the sample as in the data, i.e., cleaved tags should also be removed from sequence here",
    "type": "string"
  },
  "molecule": {
    "description": "List of molecule associated with the sample",
    "items": {"$ref": "#/$defs/Molecule"},
    "type": "array"
  }
}
```

## Recorded costs

| Measurement | Value |
|---|---:|
| Request wall time | 3,496.1 s / 58.3 min |
| Compiler wall time | 1.52 s |
| Initial reasoning wall time / tokens | 24.28 s / 819 |
| Final-generation phase wall time | 3,470.06 s |
| Sum of individual final model-call wall times | 1,893.15 s |
| Final-phase time outside those timed calls | 1,576.92 s |
| Actual prefill input tokens (all phases) | 5,817,475 |
| Total answer tokens | 17,069 |
| Final prefill GPU-event time | 613.50 s |
| Final decode GPU-event time | 473.37 s |
| Mask-host instrumentation time | 679.85 s |

GPU-event and host timings are not additive disjoint request phases. The
1,576.92-second residual is derived from enclosing and nested wall timers; this
record does not attribute it precisely to tokenization, native setup, prompt
assembly, serialization or checkpoint work. Do not label it all as masking or
all as KV recomputation. The raw result itself is about 157 MB because it stores
large prompt/trace/token payloads; this is evidence of logging volume, not a
measurement assigning the residual to disk I/O.

## Implications for the next experiment

- Preserve this case as an honestly labeled known-failure diagnostic.
- Sequential prefix reuse targets repeated prefill but cannot itself prevent a
  21,525-character repetitive answer or reduce logical context consumption.
- Profile orchestration/native-mask overhead separately; compiler speed is not
  the dominant lever here.
- Original semantic tasks with supplied facts test whether counts/content remain
  grounded. Do not silently add a made-up molecule count or truncate this schema
  and call it the same experiment.
- Length/presence prompting policies can be separate declared ablations; never
  force minimum-length witnesses and advertise preserved semantic alternatives.
