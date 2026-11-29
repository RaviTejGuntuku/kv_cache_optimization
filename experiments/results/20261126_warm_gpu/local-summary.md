# First versus repeated request latency

Raw source: experiments/results/20261126_warm_gpu/local-8192.json
Generation limits: {'document_tokens': 8192, 'hole_tokens': 1024, 'output_bytes': 32768, 'holes': 128, 'context_tokens': 32768}
Observed measurements: 45; configured repetitions per pair: 3. Only observed task/method pairs appear below; absent pairs are not successes.
Cache modes: schema=shared, baseline=shared, masks=shared
Prompt context: local; baseline brevity: True

Every success was independently revalidated. Times include failures; consult valid counts before comparing speed. First means repetition zero, not necessarily a wholly cold machine/cache. Repeats are independent trials, not retries.

| Task | Method | Valid / attempts | Attempts / expected | First seconds | First valid | Repeat median seconds | Repeat valid / attempts | Schema / baseline hits |
|---|---|---:|---:|---:|---|---:|---:|---:|
| D13 | ours_local_masks | 3/3 | 3/3 | 5.337 | True | 3.445 | 2/2 | 2/0 |
| benchmark-control-04 | ours_local_masks | 3/3 | 3/3 | 3.087 | True | 2.006 | 2/2 | 2/0 |
| benchmark-stress-35 | ours_local_masks | 0/3 | 3/3 | 2.486 | False | 1.559 | 0/2 | 2/0 |
| benchmark-control-13 | ours_local_masks | 3/3 | 3/3 | 3.041 | True | 1.908 | 2/2 | 2/0 |
| benchmark-stress-12 | ours_local_masks | 3/3 | 3/3 | 78.714 | True | 62.015 | 2/2 | 2/0 |
| benchmark-control-03 | ours_local_masks | 3/3 | 3/3 | 1.619 | True | 1.130 | 2/2 | 2/0 |
| benchmark-control-09 | ours_local_masks | 3/3 | 3/3 | 2.287 | True | 1.757 | 2/2 | 2/0 |
| benchmark-stress-26 | ours_local_masks | 3/3 | 3/3 | 6.202 | True | 4.757 | 2/2 | 2/0 |
| T02 | ours_local_masks | 3/3 | 3/3 | 3.490 | True | 2.383 | 2/2 | 2/0 |
| T05 | ours_local_masks | 3/3 | 3/3 | 2.442 | True | 1.167 | 2/2 | 2/0 |
| T06 | ours_local_masks | 3/3 | 3/3 | 3.517 | True | 2.494 | 2/2 | 2/0 |
| T08 | ours_local_masks | 3/3 | 3/3 | 20.316 | True | 9.178 | 2/2 | 2/0 |
| T10 | ours_local_masks | 3/3 | 3/3 | 6.800 | True | 5.420 | 2/2 | 2/0 |
| T11 | ours_local_masks | 3/3 | 3/3 | 6.789 | True | 4.697 | 2/2 | 2/0 |
| T18 | ours_local_masks | 3/3 | 3/3 | 17.383 | True | 4.663 | 2/2 | 2/0 |
