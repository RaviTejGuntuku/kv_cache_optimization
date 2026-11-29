# First versus repeated request latency

Raw source: experiments/results/20261126_warm_gpu/pilot-8192.json
Generation limits: {'document_tokens': 8192, 'hole_tokens': 1024, 'output_bytes': 32768, 'holes': 128, 'context_tokens': 32768}
Cache modes: schema=shared, baseline=shared, masks=shared
Prompt context: full; baseline brevity: True

Every success was independently revalidated. Times include failures; consult valid counts before comparing speed. First means repetition zero, not necessarily a wholly cold machine/cache. Repeats are independent trials, not retries.

| Task | Method | Valid / attempts | First seconds | First valid | Repeat median seconds | Repeat valid / attempts | Schema / baseline hits |
|---|---|---:|---:|---|---:|---:|---:|
| benchmark-control-04 | ours_local_masks | 2/2 | 2.223 | True | 0.717 | 1/1 | 1/0 |
| benchmark-control-04 | plain | 2/2 | 0.669 | True | 0.666 | 1/1 | 0/0 |
| benchmark-control-04 | xgrammar | 2/2 | 17.620 | True | 0.648 | 1/1 | 0/1 |
| benchmark-control-04 | xgrammar_any_order | 2/2 | 2.035 | True | 0.629 | 1/1 | 0/1 |
| benchmark-control-04 | llguidance | 2/2 | 2.103 | True | 0.953 | 1/1 | 0/1 |
| benchmark-control-04 | jsonformer | 2/2 | 1.618 | True | 1.502 | 1/1 | 0/0 |
| T08 | ours_local_masks | 2/2 | 18.515 | True | 9.846 | 1/1 | 1/0 |
| T08 | plain | 2/2 | 9.206 | True | 9.006 | 1/1 | 0/0 |
| T08 | xgrammar | 2/2 | 16.000 | True | 9.154 | 1/1 | 0/1 |
| T08 | xgrammar_any_order | 2/2 | 16.101 | True | 9.067 | 1/1 | 0/1 |
| T08 | llguidance | 0/2 | 1.213 | False | 1.111 | 0/1 | 0/0 |
| T08 | jsonformer | 2/2 | 37.281 | True | 36.026 | 1/1 | 0/0 |
