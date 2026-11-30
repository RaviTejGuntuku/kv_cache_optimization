# Feature60 termination and prompt audit

2026-11-30. Read-only audit of frozen source60a08e490 and completed study.
No prompts, masks, results, or scores were changed; no GPU reruns.

## Nemo wall-clock interruption

Task `benchson_train-o83838`, ours/resident, Mistral-Nemo NF4.
The source requests two Compose services, `web` and `db`.
The harness raised `StopRequest: request_deadline` after300.575seconds of
**whole-document generation**, not after exhausting a hole's token allowance.
There were463model calls and1,939generated tokens. Initial input1001tokens;
last input91,908tokens (native context131,072). New-prefill work90,447tokens.
The last hole was `/services/memcached/environment`: `memcached` was not a
requested service. Its partial answer copied restriction language:

```text
{"other fields": "keys matching '.+': (value type: string or
```

That answer had generated16tokens. Its certified allowance was67,619tokens;
only39,164context slots remained. The recorded `full_hole_reservation` is false.
The runtime was still asking/answering bounded questions, including invented
optional content; no evidence here establishes an actual infinite loop.
Components (nested/overlapping, do not add as disjoint wall time):91.23s mask-host,
123.01s prefill GPU,90.61s decode GPU.

[Exact output, prompts and timing](http://127.0.0.1:8771/feature60-report/3660f4edd8c6df545096.html).

## Mistral7 context exhaustion

Eleven resident cases failed; cold results agree. Three inspected chains:

| Task | Initial input tokens | Failing next prompt | Completed/model calls | Generated tokens |
|---|---:|---:|---:|---:|
| B899 |1004|32912|167|731|
| M255 |529|32956|186|1033|
| M291 |604|32793|170|790|

Native context32768. The original source occurs once, and KV prefix reuse works.
Accumulated historical questions, not answer length, dominate. These three chains
contain110860,114654,104510characters of questions respectively. They generate
41,47,34additional keys. Examples include `temperature_profile_data_3`,
`aging_environment_2`, and `wash_solution_2` absent from source.
The schemas admit additional properties; the interface repeatedly offers another
field instead of extracting a complete source-supported key set once.

Actual M255 question excerpt (middle of repeated lists omitted):

```text
What value does the request and source support for this field?
Field: /temperature_profile
Meaning: Supply the name of the next additional field as a canonical JSON string. The generator will ask for its value separately.
Restrictions: value type: string
Supply the name of the next additional field as a canonical JSON string. The generator will ask for its value separately.
Unavailable field names: "humidity_profile", "pressure_profile", ...
Choose a distinct JSON value. These canonical JSON values are unavailable for this hole. Use compact JSON, raw Unicode, and lexicographically sorted object keys. If the source requires a duplicate, report !FAIL SOURCE_SCHEMA_CONFLICT.
Already used values: "humidity_profile", "pressure_profile", ...
Answer: The field value as JSON, without an enclosing field-name object.
```

[Exact M255 prompts and failure](http://127.0.0.1:8771/feature60-report/500f500f28a89b1beb65.html).

## Contract gap and proposed next changes

`semantic_question_generation.py` records the allowance/context mismatch but only
checks whether the prompt alone fits. It does not reserve the certified answer
capacity, nor account for future question growth. Local answer termination under
its certified budget is not an unconditional end-to-end guarantee under an
independent wall-clock cutoff and finite accumulated conversation context.

Next design/implementation work (not yet applied):
- Deterministically request complete source-supported additional-key inventories,
  instead of repeated add-field/name/value choices; enforce legal keys separately.
- Deduplicate question restrictions and already-used-name lists.
- Reserve a sound completion allowance including EOS before each hole; if changing
  the allowance, update the mask's completion accounting too. Simply truncating
  generation at remaining context is unsafe.
- Bound conversation growth through a deterministic checkpoint of original source,
  accepted document state and active decisions; avoid retaining all question boilerplate.
  This has a prefill/cache cost and needs explicit measurement, not hidden truncation.
- Keep wall-clock-censored outcomes separate from token-bound exhaustion; a token
  bound does not establish a five-minute wall-clock upper bound.

Do not introduce an arbitrary hole-count rejection or repair/retry documents.
