# External long-context extraction sources

Audited 2026-11-28. Syntax observations are recorded in
`external_schema_audit.json` with pinned download URLs, canonical schema hashes
and keyword locations. Count schema records, not independent semantic cases.
No GPU evaluation or PDF parsing was performed. Page length is not model token
length; token lengths remain to be measured after a fixed document-text conversion.

| Source inspected | Schema records | anyOf | pattern | if / then | oneOf | allOf |
|---|---:|---:|---:|---:|---:|---:|
| Contextual AI ExtractBench, all five schema families | 5 | 5 | 1 | 0 | 0 | 0 |
| LlamaIndex ExtractBench, long split only | 20 | 6 | 0 | 0 | 0 | 0 |
| LongExtractBench, all 50 document schemas | 50 | 0 | 0 | 0 | 0 | 0 |

Each cell counts schemas containing the keyword, including definitions. This is
not branch coverage. The Contextual AI resume file wraps its JSON Schema under
`schema_definition`; the audit unwraps that envelope. The LlamaIndex numbers do
not describe its short/medium splits or ExtractBench Pro. JSON Schema dialect and
reference/gold compatibility need auditing before inclusion in our experiment.

## Closest match: Contextual AI ExtractBench

Primary repository: https://github.com/ContextualAI/extract-bench
Paper: https://arxiv.org/abs/2602.12247

35 PDFs paired with human-annotated gold outputs across five schema families:
research papers, financial reports, credit agreements, resumes and swimming
results. This is the ExtractBench used in our previous five-schema audit, not the
separate LlamaIndex benchmark with the same name. It provides genuine document
extraction plus nested arrays, nullable alternatives and some value constraints.

The financial-report schema has a metric value domain:

```json
{"anyOf":[{"type":"null"},{"type":"number"},{"type":"string"}]}
```

The original string branch describes reported ranges such as `33–37`; null means
unavailable. This creates a semantic decision grounded in the source rather than
merely formatting a fixed value. The schema also uses static refs and a reporting
period pattern. Caution: the downloaded period pattern has a double-escaped `d`
sequence at the regex level; intended examples such as FY2025 need explicit
schema/gold validation. Never silently repair the pattern in a benchmark run.

Recommendation: financial reports and credit agreements first, plus a research
paper for document variety. Retain the upstream evaluator's numeric tolerance and
array matching policies; schema validation is a separate strict metric. Distinct
documents sharing one schema do not establish additional schema-family coverage.

## LlamaIndex ExtractBench

Primary repository: https://github.com/run-llama/ExtractBench
Dataset: https://huggingface.co/datasets/llamaindex/ExtractBench

Separate benchmark: 370 documents, including a 20-document long split (>50 pages).
All 20 long-split schema files were inspected; six use anyOf and eight use static
refs. No inspected long-split schema uses pattern, conditionals, oneOf or allOf.
Good for extraction completeness, long lists and completion costs; weaker evidence
for complex logical constraint enforcement. Do not count this as a comprehensive
Draft 2020-12 feature benchmark.

ExtractBench Pro: https://www.extractbench.ai/pro
Its advertised conditional aggregation concerns document interpretation; that
phrase is not evidence of the JSON Schema if/then/else keywords. Its schemas were
not audited here, so do not claim conditional-schema coverage from the title.

## LongExtractBench

Primary repository: https://github.com/micro1-research/longextract-bench
Dataset: https://huggingface.co/datasets/micro1-inc/longextract-bench-50

50 PDFs with schema.json and human-reviewed ground_truth.json, including
multi-hundred-page documents. All 50 schemas inspected: objects/arrays/required,
closed objects in 46, minItems/maxItems in one; none of the requested pattern or
logical-applicator keywords. Useful length/completion test, not a substitute for
our complex-schema evaluation. Many outputs are huge, so cost/context screening
must use input/schema metadata before outcome inspection.

## Additional leads, not verified feature matches

- OmniExtractBench: https://github.com/datalab-to/omni_extract_bench combines
  extraction sources and offers deterministic scoring. Do not double-count its
  reused source documents as independent evidence. No corpus-wide keyword audit
  was performed here.
- DocFieldBench: https://github.com/Refractr-io/DocFieldBench offers original
  documents, per-field gold and separate conformance scoring, but documents are
  up to ten pages; it is not the strongest long-context match. Its constraint
  keyword coverage was not audited here.

## Evaluation recommendation

Use complementary original benchmark strata: long-context extraction for semantic
fidelity/completion and complex-schema tasks for enforcement. Report strata
separately; do not claim every task exercises both dimensions. To isolate our
text-to-JSON engine, freeze the same extracted text/OCR artifact for all methods;
label this as a text-input adaptation of PDF benchmarks, not their native PDF
leaderboard protocol. Never strengthen source schemas by adding constraints and
then call the result an unchanged benchmark task. Any such extension belongs in
the separately labeled supporting feature evaluation.
