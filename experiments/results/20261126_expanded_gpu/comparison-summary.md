# Expanded single-pass comparison

**COMPLETE:** 432/432 final measurements; 432 rows observed.

Single-pass selected-task comparison, not warm latency or representative population coverage. Valid means independently schema-conforming output, not semantic correctness. Compilation rejections/errors are not valid completions; missing/incomplete rows are unmeasured.

Times are request wall-clock seconds, including errors/rejections where measured. A fast failure is not a speedup. Single first-pass measurements can reuse process/model/domain state from preceding tasks; they are not uniformly cold or warm.
Single-pass measurements across restarted processes on the same GPU model. Each shard starts with fresh process-local caches. Not warm or uniformly cold timings.


| Method | Valid | Invalid | No document | Incomplete | Missing | Expected |
|---|---:|---:|---:|---:|---:|---:|
| ours_local_masks | 68 | 0 | 4 | 0 | 0 | 72 |
| plain | 63 | 9 | 0 | 0 | 0 | 72 |
| xgrammar | 65 | 1 | 6 | 0 | 0 | 72 |
| xgrammar_any_order | 69 | 1 | 2 | 0 | 0 | 72 |
| llguidance | 39 | 0 | 33 | 0 | 0 | 72 |
| jsonformer | 17 | 0 | 55 | 0 | 0 | 72 |

## Failure stages (not interchangeable)

| Method | Compiler rejection | Compiler error | Token limit | Hole limit | Runtime unsupported type | Runtime schema-access error | Other error |
|---|---:|---:|---:|---:|---:|---:|---:|
| ours_local_masks | 3 | 0 | 0 | 1 | 0 | 0 | 0 |
| plain | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| xgrammar | 0 | 1 | 5 | 0 | 0 | 0 | 0 |
| xgrammar_any_order | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| llguidance | 26 | 0 | 7 | 0 | 0 | 0 | 0 |
| jsonformer | 0 | 0 | 0 | 0 | 35 | 20 | 0 |

JSONformer does not have a separate ahead-of-time compiler here. Its schema-handling errors can occur before or after model work; per-row metadata distinguishes these.

| Task | ours_local_masks | plain | xgrammar | xgrammar_any_order | llguidance | jsonformer |
|---|---|---|---|---|---|---|
| D13 | valid 3.613s | valid 1.709s | valid 17.325s | valid 2.366s | no_document 398.159s | no_document 0.751s |
| benchmark-control-04 | valid 1.684s | valid 0.688s | valid 2.152s | valid 2.048s | valid 2.320s | valid 1.608s |
| benchmark-stress-35 | valid 56.750s | invalid 5.859s | valid 4.827s | valid 4.499s | no_document 1.239s | no_document 1.270s |
| benchmark-control-13 | valid 2.463s | valid 1.137s | valid 2.916s | valid 3.004s | valid 2.776s | valid 1.768s |
| benchmark-stress-12 | valid 73.431s | invalid 30.226s | valid 43.183s | valid 42.667s | no_document 1.289s | no_document 0.652s |
| benchmark-control-03 | valid 1.457s | valid 0.497s | valid 1.668s | valid 1.694s | valid 2.158s | valid 1.020s |
| benchmark-control-09 | valid 2.634s | valid 1.454s | valid 2.309s | valid 2.307s | valid 3.402s | no_document 1.255s |
| benchmark-stress-26 | valid 4.213s | valid 11.171s | valid 13.261s | valid 14.184s | no_document 1.259s | no_document 25.669s |
| T02 | valid 2.978s | valid 1.632s | valid 4.919s | valid 5.009s | valid 3.558s | no_document 1.417s |
| T05 | valid 2.709s | valid 1.999s | valid 6.566s | valid 6.287s | no_document 1.331s | no_document 1.043s |
| T06 | valid 3.745s | valid 2.195s | valid 4.651s | valid 4.351s | no_document 1.436s | valid 2.136s |
| T08 | valid 19.644s | valid 9.416s | valid 17.381s | valid 16.643s | no_document 1.364s | valid 39.133s |
| T10 | valid 7.402s | valid 6.663s | valid 13.982s | valid 14.183s | valid 11.007s | valid 4.611s |
| T11 | valid 7.297s | valid 6.016s | valid 11.040s | valid 11.552s | valid 10.819s | no_document 3.511s |
| T18 | valid 19.617s | valid 7.956s | valid 9.823s | valid 9.536s | valid 13.421s | no_document 2.090s |
| T01 | valid 3.702s | valid 2.172s | valid 3.627s | valid 3.587s | valid 4.498s | valid 1.783s |
| T03 | valid 3.183s | valid 2.676s | valid 2.717s | valid 3.317s | valid 3.926s | no_document 0.819s |
| T07 | valid 1.629s | valid 1.523s | valid 4.059s | valid 4.391s | no_document 1.770s | valid 10.001s |
| T09 | valid 6.849s | valid 11.072s | valid 11.631s | valid 12.274s | no_document 1.641s | no_document 20.976s |
| T12 | valid 6.506s | valid 6.341s | valid 7.610s | valid 7.597s | no_document 1.745s | no_document 2.687s |
| T13 | valid 9.621s | valid 8.224s | valid 9.335s | valid 9.010s | no_document 1.546s | no_document 4.001s |
| T14 | valid 2.835s | valid 3.475s | valid 4.366s | valid 4.456s | valid 6.308s | no_document 1.984s |
| T15 | valid 4.963s | valid 6.997s | valid 15.268s | valid 15.908s | valid 11.599s | no_document 1.798s |
| T16 | valid 7.606s | valid 7.828s | valid 9.423s | valid 7.925s | valid 11.165s | no_document 1.322s |
| T17 | valid 8.668s | valid 8.558s | valid 9.336s | valid 9.915s | valid 13.790s | no_document 3.050s |
| T19 | valid 6.443s | valid 7.642s | valid 12.873s | valid 12.796s | valid 11.904s | no_document 2.844s |
| T20 | no_document 0.009s | valid 12.613s | valid 20.314s | valid 20.097s | no_document 1.559s | no_document 2.006s |
| benchmark-stress-29 | valid 4.510s | invalid 8.793s | valid 4.633s | no_document 278.693s | no_document 1.631s | no_document 0.683s |
| benchmark-stress-31 | no_document 0.043s | invalid 17.054s | valid 40.073s | valid 36.270s | no_document 1.761s | no_document 0.757s |
| benchmark-stress-40 | no_document 0.602s | invalid 23.795s | invalid 64.774s | invalid 58.889s | no_document 1.903s | no_document 0.686s |
| benchmark-control-06 | valid 4.341s | valid 0.725s | valid 2.613s | valid 2.822s | valid 2.439s | valid 1.636s |
| benchmark-control-07 | valid 3.783s | valid 0.795s | valid 3.137s | valid 2.465s | valid 3.060s | valid 1.649s |
| benchmark-control-08 | valid 2.773s | valid 1.503s | valid 3.246s | valid 3.491s | valid 3.784s | valid 1.929s |
| benchmark-control-18 | valid 0.646s | valid 0.616s | valid 1.244s | valid 1.234s | valid 2.388s | valid 1.089s |
| benchmark-control-20 | valid 1.933s | valid 2.129s | valid 2.829s | valid 3.458s | valid 2.714s | no_document 0.938s |
| S01 | valid 2.353s | valid 1.996s | valid 4.306s | valid 4.394s | no_document 1.552s | valid 1.788s |
| S02 | valid 2.063s | valid 1.160s | valid 3.520s | valid 3.516s | no_document 1.644s | valid 1.371s |
| S03 | valid 2.158s | valid 1.681s | valid 4.988s | valid 5.151s | no_document 1.726s | valid 1.584s |
| S04 | valid 2.248s | valid 2.463s | valid 5.944s | valid 5.889s | no_document 1.621s | valid 1.741s |
| S05 | valid 0.631s | valid 1.605s | valid 4.077s | valid 4.105s | no_document 1.686s | valid 9.721s |
| S06 | valid 0.156s | valid 0.232s | valid 0.903s | valid 0.988s | no_document 1.717s | no_document 0.681s |
| S07 | valid 0.092s | valid 0.234s | valid 0.940s | valid 1.068s | no_document 1.745s | no_document 0.666s |
| S08 | valid 0.166s | valid 0.338s | valid 1.017s | valid 1.032s | no_document 1.684s | no_document 0.655s |
| S09 | valid 0.492s | invalid 0.453s | valid 1.032s | valid 1.029s | valid 2.247s | no_document 0.641s |
| S10 | valid 0.309s | valid 0.628s | valid 1.350s | valid 1.336s | no_document 1.719s | no_document 0.678s |
| S11 | valid 0.143s | valid 12.097s | valid 12.885s | valid 12.803s | valid 17.439s | no_document 0.639s |
| S12 | valid 0.088s | invalid 0.240s | valid 0.782s | valid 0.834s | no_document 1.542s | no_document 0.609s |
| S13 | valid 0.514s | valid 0.300s | valid 0.950s | valid 0.954s | valid 1.982s | no_document 0.649s |
| S14 | valid 0.094s | valid 0.338s | valid 1.020s | valid 0.987s | valid 2.056s | no_document 0.607s |
| N01 | valid 2.027s | valid 3.046s | valid 7.326s | valid 7.386s | no_document 1.713s | no_document 0.938s |
| N02 | valid 1.737s | valid 3.151s | valid 3.432s | valid 3.033s | no_document 1.637s | no_document 0.946s |
| B-kb_899_Normalized | valid 26.397s | valid 20.539s | no_document 302.305s | valid 38.591s | no_document 432.770s | no_document 0.748s |
| B-kb_97_Normalized | valid 12.095s | valid 11.108s | valid 27.052s | valid 31.909s | valid 19.038s | no_document 0.855s |
| B-kb_95_Normalized | valid 12.217s | invalid 9.415s | valid 29.524s | valid 25.802s | valid 16.778s | no_document 0.718s |
| B-kb_859_Normalized | valid 14.942s | valid 19.892s | valid 30.027s | valid 35.639s | valid 24.115s | no_document 0.757s |
| B-kb_159_Normalized | valid 6.025s | valid 5.502s | valid 15.546s | valid 15.345s | valid 8.832s | no_document 0.634s |
| B-kb_1028_Normalized | valid 39.987s | valid 10.232s | no_document 299.123s | valid 22.086s | no_document 395.357s | no_document 0.726s |
| B-kb_1095_Normalized | valid 41.275s | valid 10.140s | valid 18.235s | valid 18.071s | valid 15.921s | no_document 0.767s |
| B-kb_451_Normalized | valid 5.189s | invalid 4.424s | valid 6.782s | valid 6.676s | valid 6.834s | no_document 0.608s |
| B-o60293 | valid 9.179s | valid 18.452s | valid 31.377s | valid 31.149s | valid 27.435s | no_document 10.625s |
| B-kb_47_Normalized | valid 8.388s | valid 4.274s | valid 8.109s | valid 8.228s | valid 7.993s | no_document 0.642s |
| B-o60309 | valid 42.073s | valid 13.801s | no_document 320.756s | valid 23.136s | no_document 388.544s | no_document 1.604s |
| B-o30146 | no_document 41.078s | valid 36.149s | valid 74.755s | valid 59.499s | valid 75.628s | no_document 30.244s |
| B-o60299 | valid 33.599s | valid 20.849s | valid 37.031s | valid 26.679s | valid 27.349s | no_document 14.508s |
| B-sp_18_Normalized | valid 32.993s | valid 28.234s | no_document 0.719s | no_document 0.665s | no_document 444.208s | no_document 0.757s |
| B-o30342 | valid 35.990s | valid 23.113s | valid 70.771s | valid 45.117s | valid 48.914s | no_document 3.425s |
| B-kb_1050_Normalized | valid 4.263s | valid 6.372s | no_document 341.299s | valid 10.599s | no_document 468.296s | no_document 0.710s |
| B-o30221 | valid 16.388s | valid 14.550s | valid 24.100s | valid 23.707s | valid 21.027s | no_document 1.076s |
| B-o30988 | valid 12.182s | valid 14.459s | valid 28.317s | valid 26.007s | valid 27.832s | no_document 1.556s |
| B-kb_793_Normalized | valid 8.818s | valid 4.745s | valid 7.826s | valid 7.634s | valid 8.494s | no_document 0.827s |
| B-kb_835_Normalized | valid 4.702s | valid 1.876s | no_document 323.785s | valid 4.593s | no_document 460.512s | no_document 0.779s |
| B-kb_831_Normalized | valid 2.857s | valid 1.304s | valid 4.225s | valid 4.012s | valid 4.150s | no_document 0.735s |

## Observed failure reasons

| Method | Reason | Tasks |
|---|---|---|
| llguidance | TOKEN_LIMIT_EXCEEDED | D13, B-kb_899_Normalized, B-kb_1028_Normalized, B-o60309, B-sp_18_Normalized, B-kb_1050_Normalized, B-kb_835_Normalized |
| jsonformer | 'properties' | D13, benchmark-stress-26, T03, S06, S07, S08, S09, S12, S13, S14 |
| plain | additionalProperties, required | benchmark-stress-35 |
| llguidance | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf | benchmark-stress-35, benchmark-stress-26, benchmark-stress-29, benchmark-stress-40 |
| jsonformer | 'type' | benchmark-stress-35, benchmark-stress-12, benchmark-control-09, benchmark-stress-29, benchmark-stress-31, benchmark-stress-40, benchmark-control-20, S10, S11, B-kb_47_Normalized |
| plain | type | benchmark-stress-12, S09 |
| llguidance | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing https://domstol.no/dom/1.0/Domsavgjoerelse#/definitions/varighet | benchmark-stress-12 |
| jsonformer | Unsupported schema type: integer | T02, T05, T11, T18, T09, T12, T13, T15, T16, T19, T20, N01, N02, B-o60293, B-o60309, B-o30146, B-o60299, B-o30342, B-o30221, B-o30988 |
| llguidance | Unimplemented keys: ["uniqueItems"] | T05, T08, T09, T20, S06, N01, N02 |
| llguidance | Unimplemented keys: ["if", "then"] | T06, T12, T13, S01, S03 |
| llguidance | Unimplemented keys: ["else", "if", "then"] | T07, S02, S04, S05 |
| jsonformer | Unsupported schema type: ['string', 'null'] | T14, T17, B-kb_899_Normalized, B-kb_97_Normalized, B-kb_95_Normalized, B-kb_859_Normalized, B-kb_159_Normalized, B-kb_451_Normalized, B-sp_18_Normalized, B-kb_1050_Normalized, B-kb_793_Normalized, B-kb_831_Normalized |
| ours_local_masks | UNSUPPORTED_COMBINATION | T20, benchmark-stress-31, benchmark-stress-40 |
| plain | oneOf | benchmark-stress-29, benchmark-stress-31, benchmark-stress-40, B-kb_451_Normalized |
| xgrammar_any_order | TOKEN_LIMIT_EXCEEDED | benchmark-stress-29 |
| llguidance | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/dataItem | benchmark-stress-31 |
| xgrammar | oneOf | benchmark-stress-40 |
| xgrammar_any_order | oneOf | benchmark-stress-40 |
| llguidance | Unimplemented keys: ["contains", "maxContains", "minContains", "uniqueItems"] | S07 |
| llguidance | Unimplemented keys: ["contains", "maxContains", "minContains"] | S08 |
| llguidance | Unimplemented keys: ["dependentRequired"] | S10 |
| plain | enum | S12 |
| llguidance | Unimplemented keys: ["not"] | S12 |
| xgrammar | TOKEN_LIMIT_EXCEEDED | B-kb_899_Normalized, B-kb_1028_Normalized, B-o60309, B-kb_1050_Normalized, B-kb_835_Normalized |
| plain | enum, required | B-kb_95_Normalized |
| jsonformer | Unsupported schema type: ['boolean', 'null'] | B-kb_1028_Normalized |
| jsonformer | Unsupported schema type: ['array', 'null'] | B-kb_1095_Normalized, B-kb_835_Normalized |
| ours_local_masks | HOLE_LIMIT_EXCEEDED | B-o30146 |
| xgrammar | [07:16:32] /project/cpp/json_schema_converter.cc:929: Check failed: (false) is false: Integer exceeds maximum limit due to precision loss at 64-bit boundary  | B-sp_18_Normalized |
| xgrammar_any_order | [07:16:34] /project/cpp/json_schema_converter.cc:929: Check failed: (false) is false: Integer exceeds maximum limit due to precision loss at 64-bit boundary  | B-sp_18_Normalized |

Manifest SHA256: `13e7926e2d4b77a06004843ffcee780dc8a1948db6e76058e81f9797a3a78beb`
Raw SHA256: `4d80889bf79431a4fff5093619eaf050005dc24860abb97ca1c15a7487611e57`

JSON includes complete errors, validation paths, outputs, and source/binary/run metadata. JSONformer retains its native item/value limits and internal numeric retries; do not interpret the shared document-token cap as identical internal generation policies.
