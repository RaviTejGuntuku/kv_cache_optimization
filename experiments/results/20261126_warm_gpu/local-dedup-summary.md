# First versus repeated request latency

Raw source: experiments/results/20261126_warm_gpu/local-dedup-full-8192.json
Generation limits: {'document_tokens': 8192, 'hole_tokens': 1024, 'output_bytes': 32768, 'holes': 128, 'context_tokens': 32768}
Observed measurements: 45; configured repetitions per pair: 3. Only observed task/method pairs appear below; absent pairs are not successes.
Cache modes: schema=shared, baseline=shared, masks=shared
Prompt context: local; baseline brevity: True

Every success was independently revalidated. Times include failures; consult valid counts before comparing speed. First means repetition zero, not necessarily a wholly cold machine/cache. Repeats are independent trials, not retries.

| Task | Method | Valid / attempts | Attempts / expected | First seconds | First valid | Repeat median seconds | Repeat valid / attempts | Schema / baseline hits |
|---|---|---:|---:|---:|---|---:|---:|---:|
| D13 | ours_local_masks | 3/3 | 3/3 | 6.471 | True | 4.572 | 2/2 | 2/0 |
| benchmark-control-04 | ours_local_masks | 3/3 | 3/3 | 3.712 | True | 1.993 | 2/2 | 2/0 |
| benchmark-stress-35 | ours_local_masks | 3/3 | 3/3 | 5.622 | True | 4.774 | 2/2 | 2/0 |
| benchmark-control-13 | ours_local_masks | 3/3 | 3/3 | 3.215 | True | 1.926 | 2/2 | 2/0 |
| benchmark-stress-12 | ours_local_masks | 3/3 | 3/3 | 55.260 | True | 41.730 | 2/2 | 2/0 |
| benchmark-control-03 | ours_local_masks | 3/3 | 3/3 | 1.702 | True | 1.161 | 2/2 | 2/0 |
| benchmark-control-09 | ours_local_masks | 3/3 | 3/3 | 2.447 | True | 1.804 | 2/2 | 2/0 |
| benchmark-stress-26 | ours_local_masks | 3/3 | 3/3 | 4.070 | True | 2.701 | 2/2 | 2/0 |
| T02 | ours_local_masks | 3/3 | 3/3 | 3.768 | True | 2.496 | 2/2 | 2/0 |
| T05 | ours_local_masks | 3/3 | 3/3 | 2.368 | True | 1.182 | 2/2 | 2/0 |
| T06 | ours_local_masks | 3/3 | 3/3 | 3.332 | True | 2.264 | 2/2 | 2/0 |
| T08 | ours_local_masks | 3/3 | 3/3 | 18.214 | True | 9.173 | 2/2 | 2/0 |
| T10 | ours_local_masks | 3/3 | 3/3 | 6.511 | True | 6.356 | 2/2 | 2/0 |
| T11 | ours_local_masks | 3/3 | 3/3 | 6.459 | True | 4.203 | 2/2 | 2/0 |
| T18 | ours_local_masks | 3/3 | 3/3 | 18.142 | True | 5.047 | 2/2 | 2/0 |
