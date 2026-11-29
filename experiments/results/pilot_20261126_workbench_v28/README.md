# v28 manual workbench verification

The updated workbench is running on http://127.0.0.1:8773. The older server on
8772 was left intact. Model backend is unavailable; no GPU or learned-generation
result is claimed.

The task picker exposes all 30 prepared tasks. It labels original benchmark
requests, authored requests over whole schemas, and extracted subschemas separately.
The API does not return task reference answers; schema text retains exact decimals.

A browser walkthrough of D12-core-fields made 13 manual decisions and completed
with the requested three records, two matching the required-name set. Output was
117 bytes and independently validated against the extracted Draft-07 schema.
`ui-walkthrough.json` records visible decisions/output; `completed.jpg` shows the
completed UI. This is manual fixture testing, not model quality evidence.

The walkthrough exposed an incorrect prefix question: it used matching-count
wording for per-item partition decisions and treated a record as a string. All
four prompt interfaces now share deterministic questions that distinguish count
from partition choices and identify the matching field when applicable. Tests
check the actual question text, not only domain-restriction metadata.

`regression.log`: all 36 tests pass in 23.295 seconds, covering prompt renderers, workbench transport/lifecycle, record
matching and the comparison harness. Compiler/runtime artifacts remain v28.
