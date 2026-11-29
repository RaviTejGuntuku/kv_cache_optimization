# First versus repeated request latency

Raw source: experiments/results/20261126_warm_gpu/full-8192.json
Generation limits: {'document_tokens': 8192, 'hole_tokens': 1024, 'output_bytes': 32768, 'holes': 128, 'context_tokens': 32768}
Observed measurements: 270; configured repetitions per pair: 3. Only observed task/method pairs appear below; absent pairs are not successes.
Cache modes: schema=shared, baseline=shared, masks=shared
Prompt context: full; baseline brevity: True

Every success was independently revalidated. Times include failures; consult valid counts before comparing speed. First means repetition zero, not necessarily a wholly cold machine/cache. Repeats are independent trials, not retries.

| Task | Method | Valid / attempts | Attempts / expected | First seconds | First valid | Repeat median seconds | Repeat valid / attempts | Schema / baseline hits |
|---|---|---:|---:|---:|---|---:|---:|---:|
| D13 | ours_local_masks | 3/3 | 3/3 | 3.588 | True | 1.736 | 2/2 | 2/0 |
| D13 | plain | 3/3 | 3/3 | 1.885 | True | 1.949 | 2/2 | 0/0 |
| D13 | xgrammar | 3/3 | 3/3 | 16.985 | True | 1.823 | 2/2 | 0/2 |
| D13 | xgrammar_any_order | 3/3 | 3/3 | 2.327 | True | 1.822 | 2/2 | 0/2 |
| D13 | llguidance | 0/3 | 3/3 | 390.705 | False | 393.470 | 0/2 | 0/2 |
| D13 | jsonformer | 0/3 | 3/3 | 0.715 | False | 0.679 | 0/2 | 0/0 |
| benchmark-control-04 | ours_local_masks | 3/3 | 3/3 | 1.809 | True | 0.718 | 2/2 | 2/0 |
| benchmark-control-04 | plain | 3/3 | 3/3 | 0.668 | True | 0.608 | 2/2 | 0/0 |
| benchmark-control-04 | xgrammar | 3/3 | 3/3 | 2.121 | True | 0.642 | 2/2 | 0/2 |
| benchmark-control-04 | xgrammar_any_order | 3/3 | 3/3 | 2.122 | True | 0.643 | 2/2 | 0/2 |
| benchmark-control-04 | llguidance | 3/3 | 3/3 | 3.154 | True | 1.432 | 2/2 | 0/2 |
| benchmark-control-04 | jsonformer | 3/3 | 3/3 | 2.251 | True | 2.231 | 2/2 | 0/0 |
| benchmark-stress-35 | ours_local_masks | 3/3 | 3/3 | 61.809 | True | 52.948 | 2/2 | 2/0 |
| benchmark-stress-35 | plain | 0/3 | 3/3 | 6.016 | False | 6.139 | 0/2 | 0/0 |
| benchmark-stress-35 | xgrammar | 3/3 | 3/3 | 4.937 | True | 4.470 | 2/2 | 0/2 |
| benchmark-stress-35 | xgrammar_any_order | 3/3 | 3/3 | 5.568 | True | 3.998 | 2/2 | 0/2 |
| benchmark-stress-35 | llguidance | 0/3 | 3/3 | 1.225 | False | 1.195 | 0/2 | 0/0 |
| benchmark-stress-35 | jsonformer | 0/3 | 3/3 | 1.314 | False | 1.268 | 0/2 | 0/0 |
| benchmark-control-13 | ours_local_masks | 3/3 | 3/3 | 2.579 | True | 1.552 | 2/2 | 2/0 |
| benchmark-control-13 | plain | 3/3 | 3/3 | 1.194 | True | 1.287 | 2/2 | 0/0 |
| benchmark-control-13 | xgrammar | 3/3 | 3/3 | 3.235 | True | 1.290 | 2/2 | 0/2 |
| benchmark-control-13 | xgrammar_any_order | 3/3 | 3/3 | 3.148 | True | 1.247 | 2/2 | 0/2 |
| benchmark-control-13 | llguidance | 3/3 | 3/3 | 2.915 | True | 1.825 | 2/2 | 0/2 |
| benchmark-control-13 | jsonformer | 3/3 | 3/3 | 1.734 | True | 1.628 | 2/2 | 0/0 |
| benchmark-stress-12 | ours_local_masks | 3/3 | 3/3 | 71.635 | True | 59.153 | 2/2 | 2/0 |
| benchmark-stress-12 | plain | 0/3 | 3/3 | 30.322 | False | 30.621 | 0/2 | 0/0 |
| benchmark-stress-12 | xgrammar | 3/3 | 3/3 | 42.659 | True | 30.126 | 2/2 | 0/2 |
| benchmark-stress-12 | xgrammar_any_order | 3/3 | 3/3 | 44.154 | True | 29.622 | 2/2 | 0/2 |
| benchmark-stress-12 | llguidance | 0/3 | 3/3 | 1.270 | False | 1.201 | 0/2 | 0/0 |
| benchmark-stress-12 | jsonformer | 0/3 | 3/3 | 0.709 | False | 0.664 | 0/2 | 0/0 |
| benchmark-control-03 | ours_local_masks | 3/3 | 3/3 | 1.362 | True | 0.833 | 2/2 | 2/0 |
| benchmark-control-03 | plain | 3/3 | 3/3 | 0.501 | True | 0.515 | 2/2 | 0/0 |
| benchmark-control-03 | xgrammar | 3/3 | 3/3 | 1.582 | True | 0.575 | 2/2 | 0/2 |
| benchmark-control-03 | xgrammar_any_order | 3/3 | 3/3 | 1.652 | True | 0.536 | 2/2 | 0/2 |
| benchmark-control-03 | llguidance | 3/3 | 3/3 | 1.923 | True | 0.740 | 2/2 | 0/2 |
| benchmark-control-03 | jsonformer | 3/3 | 3/3 | 1.013 | True | 1.090 | 2/2 | 0/0 |
| benchmark-control-09 | ours_local_masks | 3/3 | 3/3 | 2.565 | True | 2.040 | 2/2 | 2/0 |
| benchmark-control-09 | plain | 3/3 | 3/3 | 1.535 | True | 1.540 | 2/2 | 0/0 |
| benchmark-control-09 | xgrammar | 3/3 | 3/3 | 2.250 | True | 1.513 | 2/2 | 0/2 |
| benchmark-control-09 | xgrammar_any_order | 3/3 | 3/3 | 2.238 | True | 1.484 | 2/2 | 0/2 |
| benchmark-control-09 | llguidance | 3/3 | 3/3 | 3.302 | True | 2.087 | 2/2 | 0/2 |
| benchmark-control-09 | jsonformer | 0/3 | 3/3 | 1.182 | False | 1.171 | 0/2 | 0/0 |
| benchmark-stress-26 | ours_local_masks | 3/3 | 3/3 | 4.228 | True | 2.763 | 2/2 | 2/0 |
| benchmark-stress-26 | plain | 3/3 | 3/3 | 11.349 | True | 10.739 | 2/2 | 0/0 |
| benchmark-stress-26 | xgrammar | 3/3 | 3/3 | 12.622 | True | 9.818 | 2/2 | 0/2 |
| benchmark-stress-26 | xgrammar_any_order | 3/3 | 3/3 | 14.400 | True | 10.954 | 2/2 | 0/2 |
| benchmark-stress-26 | llguidance | 0/3 | 3/3 | 1.197 | False | 1.156 | 0/2 | 0/0 |
| benchmark-stress-26 | jsonformer | 0/3 | 3/3 | 24.878 | False | 24.822 | 0/2 | 0/0 |
| T02 | ours_local_masks | 3/3 | 3/3 | 2.937 | True | 1.936 | 2/2 | 2/0 |
| T02 | plain | 3/3 | 3/3 | 1.635 | True | 1.673 | 2/2 | 0/0 |
| T02 | xgrammar | 3/3 | 3/3 | 4.055 | True | 1.663 | 2/2 | 0/2 |
| T02 | xgrammar_any_order | 3/3 | 3/3 | 4.055 | True | 1.690 | 2/2 | 0/2 |
| T02 | llguidance | 3/3 | 3/3 | 3.592 | True | 2.813 | 2/2 | 0/2 |
| T02 | jsonformer | 0/3 | 3/3 | 1.423 | False | 1.468 | 0/2 | 0/0 |
| T05 | ours_local_masks | 3/3 | 3/3 | 2.477 | True | 1.228 | 2/2 | 2/0 |
| T05 | plain | 3/3 | 3/3 | 1.901 | True | 1.990 | 2/2 | 0/0 |
| T05 | xgrammar | 3/3 | 3/3 | 6.077 | True | 2.000 | 2/2 | 0/2 |
| T05 | xgrammar_any_order | 3/3 | 3/3 | 5.921 | True | 2.016 | 2/2 | 0/2 |
| T05 | llguidance | 0/3 | 3/3 | 1.247 | False | 1.210 | 0/2 | 0/0 |
| T05 | jsonformer | 0/3 | 3/3 | 0.936 | False | 0.935 | 0/2 | 0/0 |
| T06 | ours_local_masks | 3/3 | 3/3 | 3.275 | True | 2.326 | 2/2 | 2/0 |
| T06 | plain | 3/3 | 3/3 | 1.966 | True | 1.935 | 2/2 | 0/0 |
| T06 | xgrammar | 3/3 | 3/3 | 4.061 | True | 2.028 | 2/2 | 0/2 |
| T06 | xgrammar_any_order | 3/3 | 3/3 | 4.308 | True | 2.173 | 2/2 | 0/2 |
| T06 | llguidance | 0/3 | 3/3 | 1.295 | False | 1.303 | 0/2 | 0/0 |
| T06 | jsonformer | 3/3 | 3/3 | 1.929 | True | 2.001 | 2/2 | 0/0 |
| T08 | ours_local_masks | 3/3 | 3/3 | 19.438 | True | 10.331 | 2/2 | 2/0 |
| T08 | plain | 3/3 | 3/3 | 9.721 | True | 9.317 | 2/2 | 0/0 |
| T08 | xgrammar | 3/3 | 3/3 | 16.668 | True | 9.481 | 2/2 | 0/2 |
| T08 | xgrammar_any_order | 3/3 | 3/3 | 17.474 | True | 9.648 | 2/2 | 0/2 |
| T08 | llguidance | 0/3 | 3/3 | 1.367 | False | 1.289 | 0/2 | 0/0 |
| T08 | jsonformer | 3/3 | 3/3 | 37.941 | True | 36.700 | 2/2 | 0/0 |
| T10 | ours_local_masks | 3/3 | 3/3 | 7.564 | True | 5.989 | 2/2 | 2/0 |
| T10 | plain | 3/3 | 3/3 | 6.642 | True | 6.697 | 2/2 | 0/0 |
| T10 | xgrammar | 3/3 | 3/3 | 13.545 | True | 6.531 | 2/2 | 0/2 |
| T10 | xgrammar_any_order | 3/3 | 3/3 | 13.233 | True | 6.364 | 2/2 | 0/2 |
| T10 | llguidance | 3/3 | 3/3 | 10.418 | True | 10.136 | 2/2 | 0/2 |
| T10 | jsonformer | 3/3 | 3/3 | 4.470 | True | 4.376 | 2/2 | 0/0 |
| T11 | ours_local_masks | 3/3 | 3/3 | 7.661 | True | 5.030 | 2/2 | 2/0 |
| T11 | plain | 3/3 | 3/3 | 6.137 | True | 6.242 | 2/2 | 0/0 |
| T11 | xgrammar | 3/3 | 3/3 | 10.628 | True | 6.275 | 2/2 | 0/2 |
| T11 | xgrammar_any_order | 3/3 | 3/3 | 10.602 | True | 6.491 | 2/2 | 0/2 |
| T11 | llguidance | 3/3 | 3/3 | 10.342 | True | 9.248 | 2/2 | 0/2 |
| T11 | jsonformer | 0/3 | 3/3 | 3.305 | False | 3.280 | 0/2 | 0/0 |
| T18 | ours_local_masks | 3/3 | 3/3 | 19.892 | True | 7.068 | 2/2 | 2/0 |
| T18 | plain | 3/3 | 3/3 | 12.021 | True | 7.613 | 2/2 | 0/0 |
| T18 | xgrammar | 3/3 | 3/3 | 9.048 | True | 7.800 | 2/2 | 0/2 |
| T18 | xgrammar_any_order | 3/3 | 3/3 | 9.444 | True | 7.648 | 2/2 | 0/2 |
| T18 | llguidance | 3/3 | 3/3 | 12.083 | True | 10.405 | 2/2 | 0/2 |
| T18 | jsonformer | 0/3 | 3/3 | 1.724 | False | 1.799 | 0/2 | 0/0 |
