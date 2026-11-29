# Original headroom replay: independent conformance report

**PARTIAL:** 876/880 final attempts.

Selected original headroom schemas reinterpreted under the frozen effective 2020-12 manifest. Independent schema validity is not semantic quality. Missing or started-only attempts remain pending, not failures. Final budget/context exhaustion is incomplete. Error/rejection time is not a valid-document speedup.

One enclosing Markdown fence is tolerated; duplicate object keys and nonfinite numbers are rejected. Format assertions are disabled. Rows preserve request/final/reasoning/setup timing, token budgets, pinned model revisions, and source/artifact identities.

| Model | Method | Valid | Invalid | Incomplete | Rejection | Error | Pending | Expected |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3-8B | unconstrained | 31 | 11 | 1 | 0 | 0 | 1 | 44 |
| Qwen/Qwen3-8B | xgrammar | 30 | 6 | 7 | 0 | 1 | 0 | 44 |
| Qwen/Qwen3-8B | xgrammar_any_order | 30 | 10 | 3 | 0 | 1 | 0 | 44 |
| Qwen/Qwen3-8B | llguidance | 29 | 0 | 4 | 11 | 0 | 0 | 44 |
| Qwen/Qwen3-8B | ours | 29 | 0 | 3 | 12 | 0 | 0 | 44 |
| Qwen/Qwen3-14B | unconstrained | 34 | 8 | 1 | 0 | 0 | 1 | 44 |
| Qwen/Qwen3-14B | xgrammar | 35 | 2 | 6 | 0 | 1 | 0 | 44 |
| Qwen/Qwen3-14B | xgrammar_any_order | 38 | 2 | 3 | 0 | 1 | 0 | 44 |
| Qwen/Qwen3-14B | llguidance | 28 | 0 | 5 | 11 | 0 | 0 | 44 |
| Qwen/Qwen3-14B | ours | 28 | 0 | 4 | 12 | 0 | 0 | 44 |
| mistralai/Mistral-7B-Instruct-v0.3 | unconstrained | 16 | 23 | 5 | 0 | 0 | 0 | 44 |
| mistralai/Mistral-7B-Instruct-v0.3 | xgrammar | 35 | 5 | 3 | 0 | 0 | 1 | 44 |
| mistralai/Mistral-7B-Instruct-v0.3 | xgrammar_any_order | 25 | 8 | 10 | 0 | 1 | 0 | 44 |
| mistralai/Mistral-7B-Instruct-v0.3 | llguidance | 29 | 0 | 4 | 11 | 0 | 0 | 44 |
| mistralai/Mistral-7B-Instruct-v0.3 | ours | 22 | 0 | 8 | 12 | 2 | 0 | 44 |
| mistralai/Mistral-Small-24B-Instruct-2501 | unconstrained | 38 | 5 | 0 | 0 | 0 | 1 | 44 |
| mistralai/Mistral-Small-24B-Instruct-2501 | xgrammar | 38 | 4 | 1 | 0 | 1 | 0 | 44 |
| mistralai/Mistral-Small-24B-Instruct-2501 | xgrammar_any_order | 37 | 3 | 3 | 0 | 1 | 0 | 44 |
| mistralai/Mistral-Small-24B-Instruct-2501 | llguidance | 31 | 1 | 1 | 11 | 0 | 0 | 44 |
| mistralai/Mistral-Small-24B-Instruct-2501 | ours | 26 | 0 | 3 | 12 | 3 | 0 | 44 |

## Same completed cases across all five methods

Only model–schema cases with final records for all five methods. Rejections and failures remain in the denominator.

| Method | Valid | Invalid | Incomplete | Rejected | Error | Cases |
|---|---:|---:|---:|---:|---:|---:|
| unconstrained | 119 | 47 | 6 | 0 | 0 | 172 |
| xgrammar | 138 | 17 | 17 | 0 | 0 | 172 |
| xgrammar_any_order | 130 | 23 | 19 | 0 | 0 | 172 |
| llguidance | 117 | 1 | 14 | 40 | 0 | 172 |
| ours | 105 | 0 | 18 | 44 | 5 | 172 |

## Compiler checkpoint cohorts

Original protected attempts and never-started continuation cells use separate compiler checkpoints. Pooled counts do not describe a single compiler version. Each cohort comparison includes only cases completed by all five methods inside that cohort.

| Cohort | Method | Valid | Invalid | Incomplete | Rejected | Error | Matched cases |
|---|---|---:|---:|---:|---:|---:|---:|
| original | unconstrained | 37 | 33 | 2 | 0 | 0 | 72 |
| original | xgrammar | 53 | 11 | 8 | 0 | 0 | 72 |
| original | xgrammar_any_order | 46 | 15 | 11 | 0 | 0 | 72 |
| original | llguidance | 47 | 0 | 5 | 20 | 0 | 72 |
| original | ours | 29 | 0 | 6 | 32 | 5 | 72 |
| continuation | unconstrained | 82 | 14 | 4 | 0 | 0 | 100 |
| continuation | xgrammar | 85 | 6 | 9 | 0 | 0 | 100 |
| continuation | xgrammar_any_order | 84 | 8 | 8 | 0 | 0 | 100 |
| continuation | llguidance | 70 | 1 | 9 | 20 | 0 | 100 |
| continuation | ours | 76 | 0 | 12 | 12 | 0 | 100 |

## Explicit outcome breakdown

| Model | Method | Outcome categories |
|---|---|---|
| Qwen/Qwen3-8B | unconstrained | json_malformed: 1, pending: 1, reasoning_incomplete: 1, schema_invalid: 10, valid: 31 |
| Qwen/Qwen3-8B | xgrammar | final_token_incomplete: 6, reasoning_incomplete: 1, schema_invalid: 6, valid: 30, validator_error: 1 |
| Qwen/Qwen3-8B | xgrammar_any_order | final_token_incomplete: 2, json_malformed: 3, reasoning_incomplete: 1, schema_invalid: 7, valid: 30, validator_error: 1 |
| Qwen/Qwen3-8B | llguidance | compile_rejection: 11, final_token_incomplete: 3, reasoning_incomplete: 1, valid: 29 |
| Qwen/Qwen3-8B | ours | compile_rejection: 12, context_limit: 1, deadline: 1, reasoning_incomplete: 1, valid: 29 |
| Qwen/Qwen3-14B | unconstrained | json_malformed: 1, pending: 1, reasoning_incomplete: 1, schema_invalid: 7, valid: 34 |
| Qwen/Qwen3-14B | xgrammar | final_token_incomplete: 5, reasoning_incomplete: 1, schema_invalid: 2, valid: 35, validator_error: 1 |
| Qwen/Qwen3-14B | xgrammar_any_order | final_token_incomplete: 2, reasoning_incomplete: 1, schema_invalid: 2, valid: 38, validator_error: 1 |
| Qwen/Qwen3-14B | llguidance | compile_rejection: 11, final_token_incomplete: 4, reasoning_incomplete: 1, valid: 28 |
| Qwen/Qwen3-14B | ours | compile_rejection: 12, deadline: 2, final_token_incomplete: 1, reasoning_incomplete: 1, valid: 28 |
| mistralai/Mistral-7B-Instruct-v0.3 | unconstrained | final_token_incomplete: 5, json_malformed: 3, schema_invalid: 20, valid: 16 |
| mistralai/Mistral-7B-Instruct-v0.3 | xgrammar | final_token_incomplete: 3, pending: 1, schema_invalid: 5, valid: 35 |
| mistralai/Mistral-7B-Instruct-v0.3 | xgrammar_any_order | final_token_incomplete: 10, json_malformed: 2, schema_invalid: 6, valid: 25, validator_error: 1 |
| mistralai/Mistral-7B-Instruct-v0.3 | llguidance | compile_rejection: 11, final_token_incomplete: 4, valid: 29 |
| mistralai/Mistral-7B-Instruct-v0.3 | ours | compile_rejection: 12, context_limit: 5, deadline: 2, final_token_incomplete: 1, runtime_error: 2, valid: 22 |
| mistralai/Mistral-Small-24B-Instruct-2501 | unconstrained | pending: 1, schema_invalid: 5, valid: 38 |
| mistralai/Mistral-Small-24B-Instruct-2501 | xgrammar | final_token_incomplete: 1, json_malformed: 2, schema_invalid: 2, valid: 38, validator_error: 1 |
| mistralai/Mistral-Small-24B-Instruct-2501 | xgrammar_any_order | final_token_incomplete: 3, json_malformed: 2, schema_invalid: 1, valid: 37, validator_error: 1 |
| mistralai/Mistral-Small-24B-Instruct-2501 | llguidance | compile_rejection: 11, final_token_incomplete: 1, json_malformed: 1, valid: 31 |
| mistralai/Mistral-Small-24B-Instruct-2501 | ours | compile_rejection: 12, context_limit: 1, deadline: 1, final_token_incomplete: 1, runtime_error: 3, valid: 26 |

## Per-task outcomes and time to outcome

These are times to the recorded outcome, not comparative speedups. Pending rows have no completed-request measurement.

| Model | Task | Method | Outcome | Request seconds | Final seconds | Reason |
|---|---|---|---|---:|---:|---|
| Qwen/Qwen3-8B | benchmark-stress-10 | unconstrained | schema_invalid | 27.844 | 9.821 | additionalProperties, required |
| Qwen/Qwen3-8B | benchmark-stress-10 | xgrammar | valid | 27.240 | 9.688 |  |
| Qwen/Qwen3-8B | benchmark-stress-10 | xgrammar_any_order | valid | 27.653 | 9.955 |  |
| Qwen/Qwen3-8B | benchmark-stress-10 | llguidance | valid | 26.668 | 9.417 |  |
| Qwen/Qwen3-8B | benchmark-stress-10 | ours | valid | 27.325 | 7.718 |  |
| Qwen/Qwen3-8B | benchmark-stress-25 | unconstrained | valid | 34.959 | 19.282 |  |
| Qwen/Qwen3-8B | benchmark-stress-25 | xgrammar | valid | 36.430 | 20.322 |  |
| Qwen/Qwen3-8B | benchmark-stress-25 | xgrammar_any_order | valid | 35.777 | 19.511 |  |
| Qwen/Qwen3-8B | benchmark-stress-25 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["propertyNames"] |
| Qwen/Qwen3-8B | benchmark-stress-25 | ours | compile_rejection | 0.009 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/definitions/ExtensionPrimitiveValue', 'message': 'Same-instance applicator composition is outside the initial policy'} |
| Qwen/Qwen3-8B | benchmark-stress-26 | unconstrained | valid | 22.041 | 6.291 |  |
| Qwen/Qwen3-8B | benchmark-stress-26 | xgrammar | valid | 27.515 | 9.861 |  |
| Qwen/Qwen3-8B | benchmark-stress-26 | xgrammar_any_order | valid | 24.517 | 6.959 |  |
| Qwen/Qwen3-8B | benchmark-stress-26 | llguidance | valid | 27.328 | 9.950 |  |
| Qwen/Qwen3-8B | benchmark-stress-26 | ours | valid | 32.232 | 12.844 |  |
| Qwen/Qwen3-8B | benchmark-stress-27 | unconstrained | schema_invalid | 63.473 | 38.485 | required, type |
| Qwen/Qwen3-8B | benchmark-stress-27 | xgrammar | valid | 67.072 | 39.813 |  |
| Qwen/Qwen3-8B | benchmark-stress-27 | xgrammar_any_order | schema_invalid | 65.913 | 39.947 | required |
| Qwen/Qwen3-8B | benchmark-stress-27 | llguidance | valid | 59.362 | 36.712 |  |
| Qwen/Qwen3-8B | benchmark-stress-27 | ours | deadline | 601.156 | 572.066 | request_deadline |
| Qwen/Qwen3-8B | benchmark-stress-28 | unconstrained | schema_invalid | 23.757 | 9.891 | additionalProperties, required |
| Qwen/Qwen3-8B | benchmark-stress-28 | xgrammar | valid | 25.960 | 10.539 |  |
| Qwen/Qwen3-8B | benchmark-stress-28 | xgrammar_any_order | json_malformed | 32.317 | 17.291 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| Qwen/Qwen3-8B | benchmark-stress-28 | llguidance | valid | 25.749 | 10.506 |  |
| Qwen/Qwen3-8B | benchmark-stress-28 | ours | valid | 25.243 | 9.129 |  |
| Qwen/Qwen3-8B | benchmark-stress-29 | unconstrained | valid | 31.696 | 4.236 |  |
| Qwen/Qwen3-8B | benchmark-stress-29 | xgrammar | valid | 28.608 | 2.029 |  |
| Qwen/Qwen3-8B | benchmark-stress-29 | xgrammar_any_order | valid | 30.525 | 4.095 |  |
| Qwen/Qwen3-8B | benchmark-stress-29 | llguidance | valid | 28.536 | 2.104 |  |
| Qwen/Qwen3-8B | benchmark-stress-29 | ours | valid | 31.638 | 4.392 |  |
| Qwen/Qwen3-8B | benchmark-stress-30 | unconstrained | schema_invalid | 20.089 | 5.423 | anyOf, pattern |
| Qwen/Qwen3-8B | benchmark-stress-30 | xgrammar | schema_invalid | 19.070 | 4.240 | anyOf, pattern |
| Qwen/Qwen3-8B | benchmark-stress-30 | xgrammar_any_order | schema_invalid | 20.870 | 6.107 | anyOf, pattern |
| Qwen/Qwen3-8B | benchmark-stress-30 | llguidance | compile_rejection | 0.006 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/host |
| Qwen/Qwen3-8B | benchmark-stress-30 | ours | compile_rejection | 0.052 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/cacheManagers/items/properties/handles/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key pa |
| Qwen/Qwen3-8B | benchmark-stress-31 | unconstrained | valid | 31.136 | 12.768 |  |
| Qwen/Qwen3-8B | benchmark-stress-31 | xgrammar | valid | 38.551 | 17.691 |  |
| Qwen/Qwen3-8B | benchmark-stress-31 | xgrammar_any_order | final_token_incomplete | 122.520 | 101.359 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-stress-31 | llguidance | compile_rejection | 0.005 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/dataItem |
| Qwen/Qwen3-8B | benchmark-stress-31 | ours | compile_rejection | 0.040 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/data/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key partition'} |
| Qwen/Qwen3-8B | benchmark-stress-32 | unconstrained | valid | 104.591 | 13.202 |  |
| Qwen/Qwen3-8B | benchmark-stress-32 | xgrammar | valid | 105.125 | 13.219 |  |
| Qwen/Qwen3-8B | benchmark-stress-32 | xgrammar_any_order | valid | 104.130 | 13.094 |  |
| Qwen/Qwen3-8B | benchmark-stress-32 | llguidance | valid | 105.030 | 13.311 |  |
| Qwen/Qwen3-8B | benchmark-stress-32 | ours | valid | 164.307 | 68.806 |  |
| Qwen/Qwen3-8B | benchmark-stress-33 | unconstrained | valid | 44.648 | 2.977 |  |
| Qwen/Qwen3-8B | benchmark-stress-33 | xgrammar | valid | 41.033 | 2.701 |  |
| Qwen/Qwen3-8B | benchmark-stress-33 | xgrammar_any_order | valid | 41.402 | 2.736 |  |
| Qwen/Qwen3-8B | benchmark-stress-33 | llguidance | valid | 42.069 | 2.721 |  |
| Qwen/Qwen3-8B | benchmark-stress-33 | ours | compile_rejection | 1.881 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| Qwen/Qwen3-8B | benchmark-stress-34 | unconstrained | valid | 25.240 | 2.831 |  |
| Qwen/Qwen3-8B | benchmark-stress-34 | xgrammar | valid | 25.343 | 2.641 |  |
| Qwen/Qwen3-8B | benchmark-stress-34 | xgrammar_any_order | valid | 25.150 | 2.622 |  |
| Qwen/Qwen3-8B | benchmark-stress-34 | llguidance | valid | 25.283 | 2.588 |  |
| Qwen/Qwen3-8B | benchmark-stress-34 | ours | compile_rejection | 1.693 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| Qwen/Qwen3-8B | benchmark-stress-35 | unconstrained | schema_invalid | 38.428 | 3.969 | additionalProperties |
| Qwen/Qwen3-8B | benchmark-stress-35 | xgrammar | valid | 36.909 | 2.730 |  |
| Qwen/Qwen3-8B | benchmark-stress-35 | xgrammar_any_order | json_malformed | 59.255 | 24.920 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| Qwen/Qwen3-8B | benchmark-stress-35 | llguidance | valid | 36.438 | 2.492 |  |
| Qwen/Qwen3-8B | benchmark-stress-35 | ours | valid | 39.101 | 2.894 |  |
| Qwen/Qwen3-8B | benchmark-stress-12 | unconstrained | schema_invalid | 45.740 | 30.287 | maxLength, oneOf, pattern |
| Qwen/Qwen3-8B | benchmark-stress-12 | xgrammar | schema_invalid | 52.922 | 34.762 | minLength, oneOf |
| Qwen/Qwen3-8B | benchmark-stress-12 | xgrammar_any_order | json_malformed | 53.740 | 35.524 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| Qwen/Qwen3-8B | benchmark-stress-12 | llguidance | valid | 52.837 | 35.323 |  |
| Qwen/Qwen3-8B | benchmark-stress-12 | ours | valid | 167.994 | 150.770 |  |
| Qwen/Qwen3-8B | benchmark-stress-20 | unconstrained | valid | 41.173 | 2.270 |  |
| Qwen/Qwen3-8B | benchmark-stress-20 | xgrammar | valid | 42.047 | 2.193 |  |
| Qwen/Qwen3-8B | benchmark-stress-20 | xgrammar_any_order | valid | 41.819 | 2.200 |  |
| Qwen/Qwen3-8B | benchmark-stress-20 | llguidance | valid | 42.461 | 2.317 |  |
| Qwen/Qwen3-8B | benchmark-stress-20 | ours | valid | 41.775 | 1.791 |  |
| Qwen/Qwen3-8B | benchmark-stress-36 | unconstrained | schema_invalid | 29.494 | 5.041 | oneOf |
| Qwen/Qwen3-8B | benchmark-stress-36 | xgrammar | schema_invalid | 30.333 | 5.082 | oneOf |
| Qwen/Qwen3-8B | benchmark-stress-36 | xgrammar_any_order | schema_invalid | 31.187 | 5.195 | oneOf |
| Qwen/Qwen3-8B | benchmark-stress-36 | llguidance | compile_rejection | 0.002 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/menus/menuL0 |
| Qwen/Qwen3-8B | benchmark-stress-36 | ours | compile_rejection | 0.012 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/menu/properties/entries/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| Qwen/Qwen3-8B | benchmark-stress-37 | unconstrained | valid | 19.543 | 0.894 |  |
| Qwen/Qwen3-8B | benchmark-stress-37 | xgrammar | final_token_incomplete | 121.577 | 98.197 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-stress-37 | xgrammar_any_order | valid | 24.901 | 1.584 |  |
| Qwen/Qwen3-8B | benchmark-stress-37 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| Qwen/Qwen3-8B | benchmark-stress-37 | ours | compile_rejection | 0.008 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/fields/items/anyOf/10/properties/constraints/properties/enum/oneOf/1', 'message': 'Unique item domains containing arrays ar |
| Qwen/Qwen3-8B | benchmark-stress-38 | unconstrained | schema_invalid | 31.889 | 10.873 | required |
| Qwen/Qwen3-8B | benchmark-stress-38 | xgrammar | final_token_incomplete | 126.156 | 100.076 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-stress-38 | xgrammar_any_order | schema_invalid | 35.889 | 10.134 | required |
| Qwen/Qwen3-8B | benchmark-stress-38 | llguidance | final_token_incomplete | 119.025 | 98.389 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-stress-38 | ours | compile_rejection | 0.094 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/definitions/Trigger/definitions/action/anyOf/6/properties/fnParams/items/anyOf/1/properties/symbolExpression/pattern', 'message': 'Ba |
| Qwen/Qwen3-8B | benchmark-stress-39 | unconstrained | pending | — | — | Worker stopped during independent scoring; no immutable final record exists. This is not a model-validity result. |
| Qwen/Qwen3-8B | benchmark-stress-39 | xgrammar | validator_error | 41.324 | 25.760 | ECMAScript pattern oracle failed: [eval]:3     const regexp = new RegExp(pattern, "uy");                    ^  SyntaxError: Invalid regular expression: /^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$/: Invalid esc |
| Qwen/Qwen3-8B | benchmark-stress-39 | xgrammar_any_order | validator_error | 41.301 | 25.720 | ECMAScript pattern oracle failed: [eval]:3     const regexp = new RegExp(pattern, "uy");                    ^  SyntaxError: Invalid regular expression: /^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$/: Invalid esc |
| Qwen/Qwen3-8B | benchmark-stress-39 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| Qwen/Qwen3-8B | benchmark-stress-39 | ours | compile_rejection | 0.031 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/cluster/anyOf/2/properties/compounds/items/properties/chem_struct/pattern', 'message': 'Identity escape pending'} |
| Qwen/Qwen3-8B | benchmark-stress-40 | unconstrained | schema_invalid | 28.115 | 11.946 | oneOf |
| Qwen/Qwen3-8B | benchmark-stress-40 | xgrammar | schema_invalid | 34.749 | 14.099 | oneOf |
| Qwen/Qwen3-8B | benchmark-stress-40 | xgrammar_any_order | schema_invalid | 34.353 | 13.801 | oneOf |
| Qwen/Qwen3-8B | benchmark-stress-40 | llguidance | compile_rejection | 0.006 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf |
| Qwen/Qwen3-8B | benchmark-stress-40 | ours | compile_rejection | 0.586 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/input/oneOf/0/properties/message/properties/image/properties/sbom_info', 'message': 'oneOf branches lack a proved type, req |
| Qwen/Qwen3-8B | benchmark-stress-41 | unconstrained | valid | 22.339 | 7.065 |  |
| Qwen/Qwen3-8B | benchmark-stress-41 | xgrammar | valid | 22.397 | 6.210 |  |
| Qwen/Qwen3-8B | benchmark-stress-41 | xgrammar_any_order | valid | 24.909 | 8.856 |  |
| Qwen/Qwen3-8B | benchmark-stress-41 | llguidance | valid | 21.697 | 6.313 |  |
| Qwen/Qwen3-8B | benchmark-stress-41 | ours | valid | 36.975 | 20.831 |  |
| Qwen/Qwen3-8B | benchmark-stress-42 | unconstrained | valid | 34.749 | 13.534 |  |
| Qwen/Qwen3-8B | benchmark-stress-42 | xgrammar | valid | 35.424 | 13.988 |  |
| Qwen/Qwen3-8B | benchmark-stress-42 | xgrammar_any_order | valid | 35.611 | 13.921 |  |
| Qwen/Qwen3-8B | benchmark-stress-42 | llguidance | compile_rejection | 0.002 | 0.000 | Unimplemented keys: ["if", "then"] |
| Qwen/Qwen3-8B | benchmark-stress-42 | ours | valid | 199.791 | 136.691 |  |
| Qwen/Qwen3-8B | benchmark-stress-43 | unconstrained | json_malformed | 53.334 | 32.196 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| Qwen/Qwen3-8B | benchmark-stress-43 | xgrammar | valid | 52.659 | 31.371 |  |
| Qwen/Qwen3-8B | benchmark-stress-43 | xgrammar_any_order | valid | 54.063 | 32.728 |  |
| Qwen/Qwen3-8B | benchmark-stress-43 | llguidance | valid | 52.623 | 31.317 |  |
| Qwen/Qwen3-8B | benchmark-stress-43 | ours | context_limit | 60.743 | 37.198 | 192948 tokens exceed context 40960 |
| Qwen/Qwen3-8B | benchmark-stress-44 | unconstrained | schema_invalid | 48.269 | 26.422 | required |
| Qwen/Qwen3-8B | benchmark-stress-44 | xgrammar | schema_invalid | 48.767 | 25.591 | required |
| Qwen/Qwen3-8B | benchmark-stress-44 | xgrammar_any_order | final_token_incomplete | 113.714 | 90.436 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-stress-44 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| Qwen/Qwen3-8B | benchmark-stress-44 | ours | compile_rejection | 0.815 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/events/items', 'message': 'Applicator sibling intersection pending'} |
| Qwen/Qwen3-8B | benchmark-stress-45 | unconstrained | valid | 57.551 | 4.741 |  |
| Qwen/Qwen3-8B | benchmark-stress-45 | xgrammar | final_token_incomplete | 146.349 | 91.026 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-stress-45 | xgrammar_any_order | valid | 58.972 | 3.795 |  |
| Qwen/Qwen3-8B | benchmark-stress-45 | llguidance | final_token_incomplete | 143.997 | 90.526 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-stress-45 | ours | valid | 69.023 | 15.277 |  |
| Qwen/Qwen3-8B | benchmark-control-01 | unconstrained | valid | 9.638 | 1.034 |  |
| Qwen/Qwen3-8B | benchmark-control-01 | xgrammar | valid | 9.298 | 0.954 |  |
| Qwen/Qwen3-8B | benchmark-control-01 | xgrammar_any_order | valid | 9.384 | 0.949 |  |
| Qwen/Qwen3-8B | benchmark-control-01 | llguidance | valid | 9.727 | 1.031 |  |
| Qwen/Qwen3-8B | benchmark-control-01 | ours | valid | 64.486 | 53.754 |  |
| Qwen/Qwen3-8B | benchmark-control-02 | unconstrained | valid | 9.199 | 1.156 |  |
| Qwen/Qwen3-8B | benchmark-control-02 | xgrammar | valid | 9.463 | 1.329 |  |
| Qwen/Qwen3-8B | benchmark-control-02 | xgrammar_any_order | valid | 9.652 | 1.295 |  |
| Qwen/Qwen3-8B | benchmark-control-02 | llguidance | valid | 9.391 | 1.290 |  |
| Qwen/Qwen3-8B | benchmark-control-02 | ours | valid | 11.386 | 2.824 |  |
| Qwen/Qwen3-8B | benchmark-control-03 | unconstrained | valid | 8.559 | 0.550 |  |
| Qwen/Qwen3-8B | benchmark-control-03 | xgrammar | valid | 8.695 | 0.552 |  |
| Qwen/Qwen3-8B | benchmark-control-03 | xgrammar_any_order | valid | 8.772 | 0.553 |  |
| Qwen/Qwen3-8B | benchmark-control-03 | llguidance | valid | 8.650 | 0.561 |  |
| Qwen/Qwen3-8B | benchmark-control-03 | ours | valid | 9.869 | 0.982 |  |
| Qwen/Qwen3-8B | benchmark-control-04 | unconstrained | valid | 14.685 | 0.457 |  |
| Qwen/Qwen3-8B | benchmark-control-04 | xgrammar | final_token_incomplete | 105.308 | 90.899 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-control-04 | xgrammar_any_order | valid | 14.920 | 0.494 |  |
| Qwen/Qwen3-8B | benchmark-control-04 | llguidance | final_token_incomplete | 104.652 | 90.408 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-control-04 | ours | valid | 16.361 | 0.872 |  |
| Qwen/Qwen3-8B | benchmark-control-05 | unconstrained | valid | 68.711 | 7.108 |  |
| Qwen/Qwen3-8B | benchmark-control-05 | xgrammar | valid | 69.078 | 7.019 |  |
| Qwen/Qwen3-8B | benchmark-control-05 | xgrammar_any_order | valid | 68.979 | 6.988 |  |
| Qwen/Qwen3-8B | benchmark-control-05 | llguidance | valid | 68.760 | 6.898 |  |
| Qwen/Qwen3-8B | benchmark-control-05 | ours | valid | 71.489 | 9.090 |  |
| Qwen/Qwen3-8B | benchmark-control-06 | unconstrained | valid | 20.395 | 0.703 |  |
| Qwen/Qwen3-8B | benchmark-control-06 | xgrammar | valid | 20.558 | 0.614 |  |
| Qwen/Qwen3-8B | benchmark-control-06 | xgrammar_any_order | valid | 20.594 | 0.612 |  |
| Qwen/Qwen3-8B | benchmark-control-06 | llguidance | valid | 20.419 | 0.632 |  |
| Qwen/Qwen3-8B | benchmark-control-06 | ours | valid | 21.978 | 0.947 |  |
| Qwen/Qwen3-8B | benchmark-control-07 | unconstrained | valid | 32.763 | 0.520 |  |
| Qwen/Qwen3-8B | benchmark-control-07 | xgrammar | valid | 32.979 | 0.644 |  |
| Qwen/Qwen3-8B | benchmark-control-07 | xgrammar_any_order | valid | 32.968 | 0.633 |  |
| Qwen/Qwen3-8B | benchmark-control-07 | llguidance | valid | 32.971 | 0.633 |  |
| Qwen/Qwen3-8B | benchmark-control-07 | ours | valid | 34.482 | 0.922 |  |
| Qwen/Qwen3-8B | benchmark-control-08 | unconstrained | valid | 10.363 | 1.323 |  |
| Qwen/Qwen3-8B | benchmark-control-08 | xgrammar | valid | 10.398 | 1.239 |  |
| Qwen/Qwen3-8B | benchmark-control-08 | xgrammar_any_order | valid | 10.426 | 1.291 |  |
| Qwen/Qwen3-8B | benchmark-control-08 | llguidance | valid | 10.264 | 1.232 |  |
| Qwen/Qwen3-8B | benchmark-control-08 | ours | valid | 12.386 | 2.511 |  |
| Qwen/Qwen3-8B | benchmark-control-09 | unconstrained | valid | 28.235 | 1.290 |  |
| Qwen/Qwen3-8B | benchmark-control-09 | xgrammar | valid | 28.285 | 1.144 |  |
| Qwen/Qwen3-8B | benchmark-control-09 | xgrammar_any_order | valid | 28.079 | 1.129 |  |
| Qwen/Qwen3-8B | benchmark-control-09 | llguidance | valid | 28.122 | 1.140 |  |
| Qwen/Qwen3-8B | benchmark-control-09 | ours | valid | 29.710 | 2.081 |  |
| Qwen/Qwen3-8B | benchmark-control-10 | unconstrained | valid | 17.197 | 5.240 |  |
| Qwen/Qwen3-8B | benchmark-control-10 | xgrammar | final_token_incomplete | 104.429 | 90.478 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-control-10 | xgrammar_any_order | valid | 18.211 | 4.226 |  |
| Qwen/Qwen3-8B | benchmark-control-10 | llguidance | compile_rejection | 0.002 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| Qwen/Qwen3-8B | benchmark-control-10 | ours | compile_rejection | 0.014 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/identity/properties/installTargets', 'message': 'Canonical record must be closed'} |
| Qwen/Qwen3-8B | benchmark-control-11 | unconstrained | valid | 18.301 | 0.520 |  |
| Qwen/Qwen3-8B | benchmark-control-11 | xgrammar | valid | 18.540 | 0.590 |  |
| Qwen/Qwen3-8B | benchmark-control-11 | xgrammar_any_order | valid | 18.615 | 0.604 |  |
| Qwen/Qwen3-8B | benchmark-control-11 | llguidance | valid | 18.477 | 0.591 |  |
| Qwen/Qwen3-8B | benchmark-control-11 | ours | valid | 20.102 | 1.272 |  |
| Qwen/Qwen3-8B | benchmark-control-12 | unconstrained | reasoning_incomplete | 89.088 | 0.000 | token_limit |
| Qwen/Qwen3-8B | benchmark-control-12 | xgrammar | reasoning_incomplete | 88.925 | 0.000 | token_limit |
| Qwen/Qwen3-8B | benchmark-control-12 | xgrammar_any_order | reasoning_incomplete | 89.094 | 0.000 | token_limit |
| Qwen/Qwen3-8B | benchmark-control-12 | llguidance | reasoning_incomplete | 89.000 | 0.000 | token_limit |
| Qwen/Qwen3-8B | benchmark-control-12 | ours | reasoning_incomplete | 89.546 | 0.000 | token_limit |
| Qwen/Qwen3-8B | benchmark-control-13 | unconstrained | valid | 18.119 | 0.660 |  |
| Qwen/Qwen3-8B | benchmark-control-13 | xgrammar | valid | 18.305 | 0.677 |  |
| Qwen/Qwen3-8B | benchmark-control-13 | xgrammar_any_order | valid | 18.297 | 0.695 |  |
| Qwen/Qwen3-8B | benchmark-control-13 | llguidance | valid | 18.137 | 0.676 |  |
| Qwen/Qwen3-8B | benchmark-control-13 | ours | valid | 20.152 | 1.374 |  |
| Qwen/Qwen3-8B | benchmark-control-14 | unconstrained | valid | 7.468 | 0.239 |  |
| Qwen/Qwen3-8B | benchmark-control-14 | xgrammar | valid | 7.490 | 0.242 |  |
| Qwen/Qwen3-8B | benchmark-control-14 | xgrammar_any_order | valid | 7.479 | 0.242 |  |
| Qwen/Qwen3-8B | benchmark-control-14 | llguidance | valid | 7.438 | 0.242 |  |
| Qwen/Qwen3-8B | benchmark-control-14 | ours | valid | 8.468 | 0.425 |  |
| Qwen/Qwen3-8B | benchmark-control-15 | unconstrained | valid | 13.894 | 2.274 |  |
| Qwen/Qwen3-8B | benchmark-control-15 | xgrammar | valid | 14.156 | 2.212 |  |
| Qwen/Qwen3-8B | benchmark-control-15 | xgrammar_any_order | valid | 14.243 | 2.248 |  |
| Qwen/Qwen3-8B | benchmark-control-15 | llguidance | valid | 13.787 | 2.209 |  |
| Qwen/Qwen3-8B | benchmark-control-15 | ours | valid | 13.104 | 0.671 |  |
| Qwen/Qwen3-8B | benchmark-control-16 | unconstrained | valid | 19.570 | 6.565 |  |
| Qwen/Qwen3-8B | benchmark-control-16 | xgrammar | final_token_incomplete | 103.682 | 90.140 | final_token_budget |
| Qwen/Qwen3-8B | benchmark-control-16 | xgrammar_any_order | valid | 20.121 | 6.578 |  |
| Qwen/Qwen3-8B | benchmark-control-16 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| Qwen/Qwen3-8B | benchmark-control-16 | ours | valid | 27.593 | 13.586 |  |
| Qwen/Qwen3-8B | benchmark-control-17 | unconstrained | valid | 19.468 | 5.512 |  |
| Qwen/Qwen3-8B | benchmark-control-17 | xgrammar | valid | 19.449 | 5.164 |  |
| Qwen/Qwen3-8B | benchmark-control-17 | xgrammar_any_order | schema_invalid | 19.615 | 5.241 | required |
| Qwen/Qwen3-8B | benchmark-control-17 | llguidance | valid | 19.196 | 5.206 |  |
| Qwen/Qwen3-8B | benchmark-control-17 | ours | valid | 21.432 | 6.607 |  |
| Qwen/Qwen3-8B | benchmark-control-18 | unconstrained | valid | 11.287 | 0.574 |  |
| Qwen/Qwen3-8B | benchmark-control-18 | xgrammar | valid | 11.203 | 0.474 |  |
| Qwen/Qwen3-8B | benchmark-control-18 | xgrammar_any_order | valid | 11.210 | 0.477 |  |
| Qwen/Qwen3-8B | benchmark-control-18 | llguidance | valid | 11.089 | 0.479 |  |
| Qwen/Qwen3-8B | benchmark-control-18 | ours | valid | 11.605 | 0.507 |  |
| Qwen/Qwen3-8B | benchmark-control-19 | unconstrained | valid | 33.919 | 3.297 |  |
| Qwen/Qwen3-8B | benchmark-control-19 | xgrammar | schema_invalid | 31.918 | 1.244 | type |
| Qwen/Qwen3-8B | benchmark-control-19 | xgrammar_any_order | schema_invalid | 31.914 | 1.228 | type |
| Qwen/Qwen3-8B | benchmark-control-19 | llguidance | valid | 34.246 | 3.671 |  |
| Qwen/Qwen3-8B | benchmark-control-19 | ours | valid | 41.465 | 9.948 |  |
| Qwen/Qwen3-8B | benchmark-control-20 | unconstrained | valid | 8.013 | 1.182 |  |
| Qwen/Qwen3-8B | benchmark-control-20 | xgrammar | valid | 8.128 | 1.049 |  |
| Qwen/Qwen3-8B | benchmark-control-20 | xgrammar_any_order | valid | 8.110 | 1.047 |  |
| Qwen/Qwen3-8B | benchmark-control-20 | llguidance | valid | 7.957 | 1.063 |  |
| Qwen/Qwen3-8B | benchmark-control-20 | ours | valid | 9.004 | 0.863 |  |
| Qwen/Qwen3-14B | benchmark-stress-10 | unconstrained | valid | 32.556 | 12.586 |  |
| Qwen/Qwen3-14B | benchmark-stress-10 | xgrammar | valid | 30.027 | 9.598 |  |
| Qwen/Qwen3-14B | benchmark-stress-10 | xgrammar_any_order | valid | 30.124 | 10.003 |  |
| Qwen/Qwen3-14B | benchmark-stress-10 | llguidance | valid | 29.472 | 9.383 |  |
| Qwen/Qwen3-14B | benchmark-stress-10 | ours | valid | 45.196 | 23.194 |  |
| Qwen/Qwen3-14B | benchmark-stress-25 | unconstrained | schema_invalid | 26.052 | 12.006 | pattern |
| Qwen/Qwen3-14B | benchmark-stress-25 | xgrammar | valid | 25.824 | 10.779 |  |
| Qwen/Qwen3-14B | benchmark-stress-25 | xgrammar_any_order | valid | 25.180 | 10.686 |  |
| Qwen/Qwen3-14B | benchmark-stress-25 | llguidance | compile_rejection | 0.002 | 0.000 | Unimplemented keys: ["propertyNames"] |
| Qwen/Qwen3-14B | benchmark-stress-25 | ours | compile_rejection | 0.007 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/definitions/ExtensionPrimitiveValue', 'message': 'Same-instance applicator composition is outside the initial policy'} |
| Qwen/Qwen3-14B | benchmark-stress-26 | unconstrained | valid | 25.012 | 8.237 |  |
| Qwen/Qwen3-14B | benchmark-stress-26 | xgrammar | final_token_incomplete | 135.872 | 116.103 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-stress-26 | xgrammar_any_order | valid | 26.769 | 7.252 |  |
| Qwen/Qwen3-14B | benchmark-stress-26 | llguidance | valid | 26.373 | 6.931 |  |
| Qwen/Qwen3-14B | benchmark-stress-26 | ours | valid | 34.365 | 13.820 |  |
| Qwen/Qwen3-14B | benchmark-stress-27 | unconstrained | schema_invalid | 30.162 | 11.614 | type |
| Qwen/Qwen3-14B | benchmark-stress-27 | xgrammar | valid | 31.648 | 10.809 |  |
| Qwen/Qwen3-14B | benchmark-stress-27 | xgrammar_any_order | valid | 34.446 | 12.725 |  |
| Qwen/Qwen3-14B | benchmark-stress-27 | llguidance | valid | 29.209 | 10.829 |  |
| Qwen/Qwen3-14B | benchmark-stress-27 | ours | deadline | 604.144 | 580.665 | request_deadline |
| Qwen/Qwen3-14B | benchmark-stress-28 | unconstrained | schema_invalid | 34.821 | 12.000 | pattern |
| Qwen/Qwen3-14B | benchmark-stress-28 | xgrammar | valid | 30.782 | 9.733 |  |
| Qwen/Qwen3-14B | benchmark-stress-28 | xgrammar_any_order | valid | 31.311 | 9.559 |  |
| Qwen/Qwen3-14B | benchmark-stress-28 | llguidance | valid | 30.450 | 9.278 |  |
| Qwen/Qwen3-14B | benchmark-stress-28 | ours | valid | 36.989 | 14.326 |  |
| Qwen/Qwen3-14B | benchmark-stress-29 | unconstrained | valid | 20.261 | 3.810 |  |
| Qwen/Qwen3-14B | benchmark-stress-29 | xgrammar | valid | 18.881 | 2.166 |  |
| Qwen/Qwen3-14B | benchmark-stress-29 | xgrammar_any_order | valid | 19.880 | 2.993 |  |
| Qwen/Qwen3-14B | benchmark-stress-29 | llguidance | valid | 18.629 | 2.190 |  |
| Qwen/Qwen3-14B | benchmark-stress-29 | ours | valid | 23.286 | 5.339 |  |
| Qwen/Qwen3-14B | benchmark-stress-30 | unconstrained | schema_invalid | 65.926 | 5.092 | pattern |
| Qwen/Qwen3-14B | benchmark-stress-30 | xgrammar | schema_invalid | 65.171 | 5.041 | pattern |
| Qwen/Qwen3-14B | benchmark-stress-30 | xgrammar_any_order | schema_invalid | 68.383 | 6.462 | pattern |
| Qwen/Qwen3-14B | benchmark-stress-30 | llguidance | compile_rejection | 0.003 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/host |
| Qwen/Qwen3-14B | benchmark-stress-30 | ours | compile_rejection | 0.049 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/cacheManagers/items/properties/handles/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key pa |
| Qwen/Qwen3-14B | benchmark-stress-31 | unconstrained | valid | 34.766 | 14.737 |  |
| Qwen/Qwen3-14B | benchmark-stress-31 | xgrammar | valid | 35.229 | 13.058 |  |
| Qwen/Qwen3-14B | benchmark-stress-31 | xgrammar_any_order | valid | 33.817 | 11.786 |  |
| Qwen/Qwen3-14B | benchmark-stress-31 | llguidance | compile_rejection | 0.004 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/dataItem |
| Qwen/Qwen3-14B | benchmark-stress-31 | ours | compile_rejection | 0.040 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/data/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key partition'} |
| Qwen/Qwen3-14B | benchmark-stress-32 | unconstrained | reasoning_incomplete | 109.613 | 0.000 | token_limit |
| Qwen/Qwen3-14B | benchmark-stress-32 | xgrammar | reasoning_incomplete | 108.938 | 0.000 | token_limit |
| Qwen/Qwen3-14B | benchmark-stress-32 | xgrammar_any_order | reasoning_incomplete | 108.082 | 0.000 | token_limit |
| Qwen/Qwen3-14B | benchmark-stress-32 | llguidance | reasoning_incomplete | 108.833 | 0.000 | token_limit |
| Qwen/Qwen3-14B | benchmark-stress-32 | ours | reasoning_incomplete | 113.438 | 0.000 | token_limit |
| Qwen/Qwen3-14B | benchmark-stress-33 | unconstrained | schema_invalid | 30.921 | 6.918 | enum |
| Qwen/Qwen3-14B | benchmark-stress-33 | xgrammar | valid | 27.868 | 2.620 |  |
| Qwen/Qwen3-14B | benchmark-stress-33 | xgrammar_any_order | valid | 31.616 | 6.145 |  |
| Qwen/Qwen3-14B | benchmark-stress-33 | llguidance | valid | 27.002 | 2.659 |  |
| Qwen/Qwen3-14B | benchmark-stress-33 | ours | compile_rejection | 1.673 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| Qwen/Qwen3-14B | benchmark-stress-34 | unconstrained | valid | 17.180 | 4.974 |  |
| Qwen/Qwen3-14B | benchmark-stress-34 | xgrammar | valid | 14.850 | 2.848 |  |
| Qwen/Qwen3-14B | benchmark-stress-34 | xgrammar_any_order | valid | 16.327 | 4.237 |  |
| Qwen/Qwen3-14B | benchmark-stress-34 | llguidance | valid | 14.728 | 2.744 |  |
| Qwen/Qwen3-14B | benchmark-stress-34 | ours | compile_rejection | 1.688 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| Qwen/Qwen3-14B | benchmark-stress-35 | unconstrained | valid | 12.424 | 4.088 |  |
| Qwen/Qwen3-14B | benchmark-stress-35 | xgrammar | valid | 11.505 | 3.187 |  |
| Qwen/Qwen3-14B | benchmark-stress-35 | xgrammar_any_order | valid | 12.785 | 3.973 |  |
| Qwen/Qwen3-14B | benchmark-stress-35 | llguidance | valid | 11.392 | 3.002 |  |
| Qwen/Qwen3-14B | benchmark-stress-35 | ours | valid | 20.493 | 10.547 |  |
| Qwen/Qwen3-14B | benchmark-stress-12 | unconstrained | schema_invalid | 54.544 | 36.465 | minimum |
| Qwen/Qwen3-14B | benchmark-stress-12 | xgrammar | valid | 52.042 | 32.953 |  |
| Qwen/Qwen3-14B | benchmark-stress-12 | xgrammar_any_order | final_token_incomplete | 129.979 | 111.129 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-stress-12 | llguidance | valid | 48.748 | 31.218 |  |
| Qwen/Qwen3-14B | benchmark-stress-12 | ours | valid | 350.851 | 333.010 |  |
| Qwen/Qwen3-14B | benchmark-stress-20 | unconstrained | valid | 40.977 | 6.683 |  |
| Qwen/Qwen3-14B | benchmark-stress-20 | xgrammar | valid | 39.916 | 4.470 |  |
| Qwen/Qwen3-14B | benchmark-stress-20 | xgrammar_any_order | valid | 40.311 | 4.600 |  |
| Qwen/Qwen3-14B | benchmark-stress-20 | llguidance | valid | 38.318 | 4.450 |  |
| Qwen/Qwen3-14B | benchmark-stress-20 | ours | valid | 39.682 | 4.384 |  |
| Qwen/Qwen3-14B | benchmark-stress-36 | unconstrained | schema_invalid | 34.832 | 3.527 | oneOf |
| Qwen/Qwen3-14B | benchmark-stress-36 | xgrammar | schema_invalid | 33.989 | 2.079 | oneOf |
| Qwen/Qwen3-14B | benchmark-stress-36 | xgrammar_any_order | schema_invalid | 35.967 | 2.215 | oneOf |
| Qwen/Qwen3-14B | benchmark-stress-36 | llguidance | compile_rejection | 0.003 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/menus/menuL0 |
| Qwen/Qwen3-14B | benchmark-stress-36 | ours | compile_rejection | 0.011 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/menu/properties/entries/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| Qwen/Qwen3-14B | benchmark-stress-37 | unconstrained | valid | 15.266 | 1.423 |  |
| Qwen/Qwen3-14B | benchmark-stress-37 | xgrammar | valid | 19.676 | 0.910 |  |
| Qwen/Qwen3-14B | benchmark-stress-37 | xgrammar_any_order | valid | 18.757 | 0.924 |  |
| Qwen/Qwen3-14B | benchmark-stress-37 | llguidance | compile_rejection | 0.005 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| Qwen/Qwen3-14B | benchmark-stress-37 | ours | compile_rejection | 0.015 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/fields/items/anyOf/10/properties/constraints/properties/enum/oneOf/1', 'message': 'Unique item domains containing arrays ar |
| Qwen/Qwen3-14B | benchmark-stress-38 | unconstrained | valid | 33.606 | 19.904 |  |
| Qwen/Qwen3-14B | benchmark-stress-38 | xgrammar | final_token_incomplete | 130.280 | 112.164 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-stress-38 | xgrammar_any_order | final_token_incomplete | 130.746 | 112.212 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-stress-38 | llguidance | final_token_incomplete | 125.323 | 111.413 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-stress-38 | ours | compile_rejection | 0.098 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/definitions/Trigger/definitions/action/anyOf/6/properties/fnParams/items/anyOf/1/properties/symbolExpression/pattern', 'message': 'Ba |
| Qwen/Qwen3-14B | benchmark-stress-39 | unconstrained | pending | — | — | Worker stopped during independent scoring; no immutable final record exists. This is not a model-validity result. |
| Qwen/Qwen3-14B | benchmark-stress-39 | xgrammar | validator_error | 23.269 | 7.371 | ECMAScript pattern oracle failed: [eval]:3     const regexp = new RegExp(pattern, "uy");                    ^  SyntaxError: Invalid regular expression: /^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$/: Invalid esc |
| Qwen/Qwen3-14B | benchmark-stress-39 | xgrammar_any_order | validator_error | 22.840 | 7.220 | ECMAScript pattern oracle failed: [eval]:3     const regexp = new RegExp(pattern, "uy");                    ^  SyntaxError: Invalid regular expression: /^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$/: Invalid esc |
| Qwen/Qwen3-14B | benchmark-stress-39 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| Qwen/Qwen3-14B | benchmark-stress-39 | ours | compile_rejection | 0.019 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/cluster', 'message': 'Applicator sibling intersection pending'} |
| Qwen/Qwen3-14B | benchmark-stress-40 | unconstrained | valid | 39.570 | 11.935 |  |
| Qwen/Qwen3-14B | benchmark-stress-40 | xgrammar | valid | 42.113 | 9.976 |  |
| Qwen/Qwen3-14B | benchmark-stress-40 | xgrammar_any_order | valid | 42.156 | 9.964 |  |
| Qwen/Qwen3-14B | benchmark-stress-40 | llguidance | compile_rejection | 0.003 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf |
| Qwen/Qwen3-14B | benchmark-stress-40 | ours | compile_rejection | 0.582 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/input/oneOf/0/properties/message/properties/image/properties/sbom_info', 'message': 'oneOf branches lack a proved type, req |
| Qwen/Qwen3-14B | benchmark-stress-41 | unconstrained | valid | 28.811 | 9.517 |  |
| Qwen/Qwen3-14B | benchmark-stress-41 | xgrammar | valid | 30.922 | 10.918 |  |
| Qwen/Qwen3-14B | benchmark-stress-41 | xgrammar_any_order | valid | 30.854 | 10.895 |  |
| Qwen/Qwen3-14B | benchmark-stress-41 | llguidance | final_token_incomplete | 114.647 | 96.428 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-stress-41 | ours | final_token_incomplete | 419.033 | 400.074 | DOCUMENT_TOKEN_LIMIT_EXCEEDED |
| Qwen/Qwen3-14B | benchmark-stress-42 | unconstrained | valid | 21.420 | 7.958 |  |
| Qwen/Qwen3-14B | benchmark-stress-42 | xgrammar | valid | 19.899 | 6.258 |  |
| Qwen/Qwen3-14B | benchmark-stress-42 | xgrammar_any_order | valid | 19.864 | 6.197 |  |
| Qwen/Qwen3-14B | benchmark-stress-42 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| Qwen/Qwen3-14B | benchmark-stress-42 | ours | valid | 214.249 | 159.049 |  |
| Qwen/Qwen3-14B | benchmark-stress-43 | unconstrained | json_malformed | 55.368 | 35.828 | Invalid JSON: Invalid control character at: line 117 column 36 (char 2589) |
| Qwen/Qwen3-14B | benchmark-stress-43 | xgrammar | valid | 44.385 | 24.665 |  |
| Qwen/Qwen3-14B | benchmark-stress-43 | xgrammar_any_order | valid | 35.359 | 15.602 |  |
| Qwen/Qwen3-14B | benchmark-stress-43 | llguidance | valid | 44.063 | 24.574 |  |
| Qwen/Qwen3-14B | benchmark-stress-43 | ours | deadline | 600.791 | 578.937 | request_deadline |
| Qwen/Qwen3-14B | benchmark-stress-44 | unconstrained | valid | 68.357 | 28.558 |  |
| Qwen/Qwen3-14B | benchmark-stress-44 | xgrammar | valid | 66.167 | 24.168 |  |
| Qwen/Qwen3-14B | benchmark-stress-44 | xgrammar_any_order | valid | 65.927 | 24.069 |  |
| Qwen/Qwen3-14B | benchmark-stress-44 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| Qwen/Qwen3-14B | benchmark-stress-44 | ours | compile_rejection | 0.783 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/events/items', 'message': 'Applicator sibling intersection pending'} |
| Qwen/Qwen3-14B | benchmark-stress-45 | unconstrained | valid | 35.049 | 4.127 |  |
| Qwen/Qwen3-14B | benchmark-stress-45 | xgrammar | valid | 37.455 | 3.588 |  |
| Qwen/Qwen3-14B | benchmark-stress-45 | xgrammar_any_order | valid | 37.366 | 3.488 |  |
| Qwen/Qwen3-14B | benchmark-stress-45 | llguidance | valid | 34.736 | 3.515 |  |
| Qwen/Qwen3-14B | benchmark-stress-45 | ours | valid | 39.075 | 7.035 |  |
| Qwen/Qwen3-14B | benchmark-control-01 | unconstrained | valid | 16.925 | 0.661 |  |
| Qwen/Qwen3-14B | benchmark-control-01 | xgrammar | valid | 16.956 | 0.651 |  |
| Qwen/Qwen3-14B | benchmark-control-01 | xgrammar_any_order | valid | 17.133 | 0.658 |  |
| Qwen/Qwen3-14B | benchmark-control-01 | llguidance | valid | 17.059 | 0.673 |  |
| Qwen/Qwen3-14B | benchmark-control-01 | ours | valid | 77.738 | 59.786 |  |
| Qwen/Qwen3-14B | benchmark-control-02 | unconstrained | valid | 9.249 | 1.311 |  |
| Qwen/Qwen3-14B | benchmark-control-02 | xgrammar | valid | 9.223 | 1.303 |  |
| Qwen/Qwen3-14B | benchmark-control-02 | xgrammar_any_order | valid | 9.207 | 1.344 |  |
| Qwen/Qwen3-14B | benchmark-control-02 | llguidance | valid | 9.197 | 1.302 |  |
| Qwen/Qwen3-14B | benchmark-control-02 | ours | valid | 11.251 | 2.943 |  |
| Qwen/Qwen3-14B | benchmark-control-03 | unconstrained | valid | 12.974 | 0.651 |  |
| Qwen/Qwen3-14B | benchmark-control-03 | xgrammar | final_token_incomplete | 115.996 | 103.545 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-control-03 | xgrammar_any_order | valid | 13.154 | 0.696 |  |
| Qwen/Qwen3-14B | benchmark-control-03 | llguidance | final_token_incomplete | 115.435 | 103.065 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-control-03 | ours | valid | 14.536 | 1.364 |  |
| Qwen/Qwen3-14B | benchmark-control-04 | unconstrained | valid | 27.694 | 0.494 |  |
| Qwen/Qwen3-14B | benchmark-control-04 | xgrammar | final_token_incomplete | 130.663 | 103.429 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-control-04 | xgrammar_any_order | valid | 27.892 | 0.501 |  |
| Qwen/Qwen3-14B | benchmark-control-04 | llguidance | valid | 27.727 | 0.510 |  |
| Qwen/Qwen3-14B | benchmark-control-04 | ours | valid | 29.380 | 0.869 |  |
| Qwen/Qwen3-14B | benchmark-control-05 | unconstrained | valid | 21.834 | 8.353 |  |
| Qwen/Qwen3-14B | benchmark-control-05 | xgrammar | valid | 20.409 | 6.858 |  |
| Qwen/Qwen3-14B | benchmark-control-05 | xgrammar_any_order | valid | 20.296 | 6.841 |  |
| Qwen/Qwen3-14B | benchmark-control-05 | llguidance | valid | 20.168 | 6.808 |  |
| Qwen/Qwen3-14B | benchmark-control-05 | ours | valid | 24.701 | 10.482 |  |
| Qwen/Qwen3-14B | benchmark-control-06 | unconstrained | valid | 11.460 | 0.608 |  |
| Qwen/Qwen3-14B | benchmark-control-06 | xgrammar | valid | 11.646 | 0.576 |  |
| Qwen/Qwen3-14B | benchmark-control-06 | xgrammar_any_order | valid | 11.642 | 0.576 |  |
| Qwen/Qwen3-14B | benchmark-control-06 | llguidance | valid | 11.426 | 0.586 |  |
| Qwen/Qwen3-14B | benchmark-control-06 | ours | valid | 14.598 | 2.485 |  |
| Qwen/Qwen3-14B | benchmark-control-07 | unconstrained | valid | 25.827 | 0.417 |  |
| Qwen/Qwen3-14B | benchmark-control-07 | xgrammar | valid | 25.959 | 0.397 |  |
| Qwen/Qwen3-14B | benchmark-control-07 | xgrammar_any_order | valid | 25.912 | 0.419 |  |
| Qwen/Qwen3-14B | benchmark-control-07 | llguidance | valid | 25.796 | 0.397 |  |
| Qwen/Qwen3-14B | benchmark-control-07 | ours | valid | 28.895 | 2.322 |  |
| Qwen/Qwen3-14B | benchmark-control-08 | unconstrained | valid | 12.327 | 1.483 |  |
| Qwen/Qwen3-14B | benchmark-control-08 | xgrammar | valid | 12.250 | 1.237 |  |
| Qwen/Qwen3-14B | benchmark-control-08 | xgrammar_any_order | valid | 12.204 | 1.257 |  |
| Qwen/Qwen3-14B | benchmark-control-08 | llguidance | valid | 12.091 | 1.282 |  |
| Qwen/Qwen3-14B | benchmark-control-08 | ours | valid | 14.585 | 2.908 |  |
| Qwen/Qwen3-14B | benchmark-control-09 | unconstrained | valid | 24.207 | 1.745 |  |
| Qwen/Qwen3-14B | benchmark-control-09 | xgrammar | valid | 23.659 | 1.335 |  |
| Qwen/Qwen3-14B | benchmark-control-09 | xgrammar_any_order | valid | 22.908 | 1.303 |  |
| Qwen/Qwen3-14B | benchmark-control-09 | llguidance | final_token_incomplete | 125.556 | 103.910 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-control-09 | ours | valid | 25.889 | 2.708 |  |
| Qwen/Qwen3-14B | benchmark-control-10 | unconstrained | valid | 28.160 | 5.443 |  |
| Qwen/Qwen3-14B | benchmark-control-10 | xgrammar | valid | 29.094 | 4.378 |  |
| Qwen/Qwen3-14B | benchmark-control-10 | xgrammar_any_order | valid | 29.227 | 4.513 |  |
| Qwen/Qwen3-14B | benchmark-control-10 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| Qwen/Qwen3-14B | benchmark-control-10 | ours | compile_rejection | 0.015 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/identity/properties/installTargets', 'message': 'Canonical record must be closed'} |
| Qwen/Qwen3-14B | benchmark-control-11 | unconstrained | valid | 9.649 | 0.591 |  |
| Qwen/Qwen3-14B | benchmark-control-11 | xgrammar | valid | 9.739 | 0.597 |  |
| Qwen/Qwen3-14B | benchmark-control-11 | xgrammar_any_order | valid | 9.690 | 0.597 |  |
| Qwen/Qwen3-14B | benchmark-control-11 | llguidance | valid | 9.663 | 0.601 |  |
| Qwen/Qwen3-14B | benchmark-control-11 | ours | valid | 11.147 | 1.293 |  |
| Qwen/Qwen3-14B | benchmark-control-12 | unconstrained | valid | 126.914 | 56.714 |  |
| Qwen/Qwen3-14B | benchmark-control-12 | xgrammar | valid | 127.439 | 57.210 |  |
| Qwen/Qwen3-14B | benchmark-control-12 | xgrammar_any_order | valid | 127.982 | 57.440 |  |
| Qwen/Qwen3-14B | benchmark-control-12 | llguidance | valid | 127.671 | 57.405 |  |
| Qwen/Qwen3-14B | benchmark-control-12 | ours | valid | 256.535 | 185.869 |  |
| Qwen/Qwen3-14B | benchmark-control-13 | unconstrained | valid | 37.447 | 0.895 |  |
| Qwen/Qwen3-14B | benchmark-control-13 | xgrammar | valid | 37.835 | 0.730 |  |
| Qwen/Qwen3-14B | benchmark-control-13 | xgrammar_any_order | valid | 37.072 | 0.721 |  |
| Qwen/Qwen3-14B | benchmark-control-13 | llguidance | valid | 36.651 | 0.717 |  |
| Qwen/Qwen3-14B | benchmark-control-13 | ours | valid | 39.422 | 1.588 |  |
| Qwen/Qwen3-14B | benchmark-control-14 | unconstrained | valid | 4.963 | 0.282 |  |
| Qwen/Qwen3-14B | benchmark-control-14 | xgrammar | valid | 4.986 | 0.260 |  |
| Qwen/Qwen3-14B | benchmark-control-14 | xgrammar_any_order | valid | 4.983 | 0.250 |  |
| Qwen/Qwen3-14B | benchmark-control-14 | llguidance | valid | 4.962 | 0.250 |  |
| Qwen/Qwen3-14B | benchmark-control-14 | ours | valid | 5.982 | 0.461 |  |
| Qwen/Qwen3-14B | benchmark-control-15 | unconstrained | valid | 10.681 | 2.577 |  |
| Qwen/Qwen3-14B | benchmark-control-15 | xgrammar | valid | 10.944 | 2.195 |  |
| Qwen/Qwen3-14B | benchmark-control-15 | xgrammar_any_order | valid | 10.586 | 2.130 |  |
| Qwen/Qwen3-14B | benchmark-control-15 | llguidance | valid | 10.174 | 2.105 |  |
| Qwen/Qwen3-14B | benchmark-control-15 | ours | valid | 9.728 | 0.820 |  |
| Qwen/Qwen3-14B | benchmark-control-16 | unconstrained | valid | 45.654 | 6.844 |  |
| Qwen/Qwen3-14B | benchmark-control-16 | xgrammar | final_token_incomplete | 141.057 | 101.655 | final_token_budget |
| Qwen/Qwen3-14B | benchmark-control-16 | xgrammar_any_order | valid | 45.545 | 6.015 |  |
| Qwen/Qwen3-14B | benchmark-control-16 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| Qwen/Qwen3-14B | benchmark-control-16 | ours | valid | 54.926 | 14.892 |  |
| Qwen/Qwen3-14B | benchmark-control-17 | unconstrained | valid | 20.762 | 4.686 |  |
| Qwen/Qwen3-14B | benchmark-control-17 | xgrammar | valid | 21.294 | 4.697 |  |
| Qwen/Qwen3-14B | benchmark-control-17 | xgrammar_any_order | valid | 21.306 | 4.678 |  |
| Qwen/Qwen3-14B | benchmark-control-17 | llguidance | valid | 20.786 | 4.632 |  |
| Qwen/Qwen3-14B | benchmark-control-17 | ours | valid | 22.099 | 5.194 |  |
| Qwen/Qwen3-14B | benchmark-control-18 | unconstrained | valid | 11.723 | 0.777 |  |
| Qwen/Qwen3-14B | benchmark-control-18 | xgrammar | valid | 11.615 | 0.643 |  |
| Qwen/Qwen3-14B | benchmark-control-18 | xgrammar_any_order | valid | 11.609 | 0.652 |  |
| Qwen/Qwen3-14B | benchmark-control-18 | llguidance | valid | 11.621 | 0.650 |  |
| Qwen/Qwen3-14B | benchmark-control-18 | ours | valid | 12.787 | 1.511 |  |
| Qwen/Qwen3-14B | benchmark-control-19 | unconstrained | valid | 25.918 | 3.544 |  |
| Qwen/Qwen3-14B | benchmark-control-19 | xgrammar | valid | 25.449 | 3.080 |  |
| Qwen/Qwen3-14B | benchmark-control-19 | xgrammar_any_order | valid | 25.493 | 3.082 |  |
| Qwen/Qwen3-14B | benchmark-control-19 | llguidance | valid | 25.417 | 3.069 |  |
| Qwen/Qwen3-14B | benchmark-control-19 | ours | valid | 31.770 | 8.626 |  |
| Qwen/Qwen3-14B | benchmark-control-20 | unconstrained | valid | 36.126 | 1.429 |  |
| Qwen/Qwen3-14B | benchmark-control-20 | xgrammar | valid | 35.355 | 0.433 |  |
| Qwen/Qwen3-14B | benchmark-control-20 | xgrammar_any_order | valid | 35.996 | 1.062 |  |
| Qwen/Qwen3-14B | benchmark-control-20 | llguidance | valid | 35.161 | 0.423 |  |
| Qwen/Qwen3-14B | benchmark-control-20 | ours | valid | 36.988 | 0.948 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-10 | unconstrained | schema_invalid | 24.860 | 11.723 | additionalProperties, required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-10 | xgrammar | final_token_incomplete | 82.660 | 69.732 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-10 | xgrammar_any_order | final_token_incomplete | 81.102 | 68.230 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-10 | llguidance | final_token_incomplete | 80.581 | 67.767 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-10 | ours | runtime_error | 16.957 | 2.632 | {'status': 'error', 'message': 'Excluded wire outside base domain'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-25 | unconstrained | schema_invalid | 26.626 | 9.551 | maxLength |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-25 | xgrammar | schema_invalid | 26.945 | 9.642 | maxLength |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-25 | xgrammar_any_order | schema_invalid | 34.719 | 17.577 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-25 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["propertyNames"] |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-25 | ours | compile_rejection | 0.008 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/definitions/ExtensionPrimitiveValue', 'message': 'Same-instance applicator composition is outside the initial policy'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-26 | unconstrained | schema_invalid | 16.189 | 8.357 | oneOf, pattern, type |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-26 | xgrammar | valid | 14.995 | 6.995 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-26 | xgrammar_any_order | valid | 15.186 | 6.996 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-26 | llguidance | valid | 15.103 | 7.095 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-26 | ours | runtime_error | 52.219 | 43.268 | {'status': 'error', 'message': 'Excluded wire outside base domain'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-27 | unconstrained | schema_invalid | 13.905 | 6.079 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-27 | xgrammar | valid | 16.889 | 8.332 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-27 | xgrammar_any_order | final_token_incomplete | 73.824 | 65.348 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-27 | llguidance | valid | 15.632 | 7.670 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-27 | ours | context_limit | 123.577 | 110.614 | 33407 tokens exceed context 32768 |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-28 | unconstrained | schema_invalid | 27.805 | 10.669 | pattern |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-28 | xgrammar | valid | 28.144 | 11.174 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-28 | xgrammar_any_order | valid | 28.011 | 11.190 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-28 | llguidance | valid | 26.037 | 10.331 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-28 | ours | final_token_incomplete | 139.878 | 122.460 | DOCUMENT_TOKEN_LIMIT_EXCEEDED |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-29 | unconstrained | schema_invalid | 13.130 | 4.406 | oneOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-29 | xgrammar | valid | 14.629 | 5.968 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-29 | xgrammar_any_order | valid | 14.264 | 5.578 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-29 | llguidance | valid | 14.629 | 5.942 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-29 | ours | valid | 40.850 | 31.267 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-30 | unconstrained | schema_invalid | 23.005 | 9.421 | anyOf, pattern |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-30 | xgrammar | schema_invalid | 22.817 | 10.449 | anyOf, pattern |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-30 | xgrammar_any_order | valid | 20.751 | 7.858 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-30 | llguidance | compile_rejection | 0.002 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/host |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-30 | ours | compile_rejection | 0.049 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/cacheManagers/items/properties/handles/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key pa |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-31 | unconstrained | schema_invalid | 13.968 | 3.004 | minItems, required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-31 | xgrammar | valid | 26.260 | 14.494 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-31 | xgrammar_any_order | schema_invalid | 24.558 | 13.080 | oneOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-31 | llguidance | compile_rejection | 0.003 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/dataItem |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-31 | ours | compile_rejection | 0.045 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/data/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key partition'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-32 | unconstrained | schema_invalid | 33.918 | 19.665 | additionalProperties, required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-32 | xgrammar | valid | 31.134 | 16.958 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-32 | xgrammar_any_order | valid | 30.484 | 16.422 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-32 | llguidance | final_token_incomplete | 84.701 | 70.846 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-32 | ours | valid | 232.269 | 214.832 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-33 | unconstrained | valid | 9.171 | 2.842 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-33 | xgrammar | valid | 8.204 | 1.662 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-33 | xgrammar_any_order | valid | 8.167 | 1.692 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-33 | llguidance | valid | 7.982 | 1.661 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-33 | ours | compile_rejection | 1.665 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-34 | unconstrained | final_token_incomplete | 84.848 | 71.898 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-34 | xgrammar | valid | 15.958 | 3.111 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-34 | xgrammar_any_order | valid | 16.223 | 3.134 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-34 | llguidance | valid | 16.242 | 3.117 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-34 | ours | compile_rejection | 1.700 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-35 | unconstrained | schema_invalid | 11.494 | 3.599 | additionalProperties, required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-35 | xgrammar | valid | 11.704 | 4.082 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-35 | xgrammar_any_order | json_malformed | 11.468 | 3.850 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-35 | llguidance | valid | 11.207 | 3.620 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-35 | ours | valid | 13.036 | 4.368 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-12 | unconstrained | schema_invalid | 27.519 | 16.231 | oneOf, pattern, required, type |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-12 | xgrammar | schema_invalid | 40.013 | 28.135 | minLength, oneOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-12 | xgrammar_any_order | final_token_incomplete | 82.304 | 70.645 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-12 | llguidance | valid | 36.585 | 25.218 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-12 | ours | valid | 206.069 | 194.743 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-20 | unconstrained | schema_invalid | 15.058 | 4.714 | minItems, minimum, required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-20 | xgrammar | valid | 14.329 | 3.635 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-20 | xgrammar_any_order | valid | 18.060 | 7.558 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-20 | llguidance | valid | 13.838 | 3.560 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-20 | ours | context_limit | 183.289 | 172.263 | 33118 tokens exceed context 32768 |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-36 | unconstrained | schema_invalid | 11.227 | 5.257 | oneOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-36 | xgrammar | schema_invalid | 8.745 | 2.546 | oneOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-36 | xgrammar_any_order | schema_invalid | 8.901 | 2.611 | oneOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-36 | llguidance | compile_rejection | 0.002 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/menus/menuL0 |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-36 | ours | compile_rejection | 0.012 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/menu/properties/entries/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-37 | unconstrained | valid | 12.422 | 2.672 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-37 | xgrammar | valid | 13.267 | 2.612 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-37 | xgrammar_any_order | valid | 13.472 | 2.615 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-37 | llguidance | compile_rejection | 0.004 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-37 | ours | compile_rejection | 0.013 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/fields/items/anyOf/10/properties/constraints/properties/enum/oneOf/1', 'message': 'Unique item domains containing arrays ar |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-38 | unconstrained | json_malformed | 36.889 | 19.496 | Invalid JSON: Expecting value: line 119 column 5 (char 2520) |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-38 | xgrammar | final_token_incomplete | 88.933 | 70.759 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-38 | xgrammar_any_order | final_token_incomplete | 89.236 | 70.913 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-38 | llguidance | valid | 40.585 | 23.452 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-38 | ours | compile_rejection | 0.093 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/definitions/Trigger/definitions/action/anyOf/6/properties/fnParams/items/anyOf/1/properties/symbolExpression/pattern', 'message': 'Ba |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-39 | unconstrained | final_token_incomplete | 86.161 | 69.657 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-39 | xgrammar | pending | — | — | Worker stopped during independent scoring; no immutable final record exists. This is not a model-validity result. |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-39 | xgrammar_any_order | validator_error | 25.419 | 10.267 | ECMAScript pattern oracle failed: [eval]:3     const regexp = new RegExp(pattern, "uy");                    ^  SyntaxError: Invalid regular expression: /^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$/: Invalid esc |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-39 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-39 | ours | compile_rejection | 0.031 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/cluster/anyOf/2/properties/compounds/items/properties/chem_struct/pattern', 'message': 'Identity escape pending'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-40 | unconstrained | final_token_incomplete | 70.725 | 62.966 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-40 | xgrammar | valid | 23.633 | 14.916 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-40 | xgrammar_any_order | final_token_incomplete | 72.884 | 64.228 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-40 | llguidance | compile_rejection | 0.004 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-40 | ours | compile_rejection | 0.577 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/input/oneOf/0/properties/message/properties/image/properties/sbom_info', 'message': 'oneOf branches lack a proved type, req |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-41 | unconstrained | valid | 21.665 | 10.662 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-41 | xgrammar | valid | 22.619 | 11.049 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-41 | xgrammar_any_order | json_malformed | 21.770 | 10.041 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-41 | llguidance | final_token_incomplete | 78.478 | 67.049 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-41 | ours | deadline | 600.563 | 589.106 | request_deadline |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-42 | unconstrained | final_token_incomplete | 85.474 | 66.547 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-42 | xgrammar | valid | 28.189 | 10.051 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-42 | xgrammar_any_order | final_token_incomplete | 83.462 | 65.003 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-42 | llguidance | compile_rejection | 0.002 | 0.000 | Unimplemented keys: ["if", "then"] |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-42 | ours | context_limit | 147.379 | 87.660 | 39325 tokens exceed context 32768 |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-43 | unconstrained | schema_invalid | 32.824 | 22.223 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-43 | xgrammar | valid | 29.020 | 18.348 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-43 | xgrammar_any_order | final_token_incomplete | 75.236 | 64.581 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-43 | llguidance | valid | 28.768 | 18.139 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-43 | ours | deadline | 601.924 | 589.215 | request_deadline |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-44 | unconstrained | final_token_incomplete | 74.498 | 63.736 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-44 | xgrammar | schema_invalid | 34.798 | 23.470 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-44 | xgrammar_any_order | final_token_incomplete | 75.730 | 64.554 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-44 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-44 | ours | compile_rejection | 0.800 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/events/items', 'message': 'Applicator sibling intersection pending'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-45 | unconstrained | schema_invalid | 18.389 | 6.877 | anyOf, required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-45 | xgrammar | valid | 18.452 | 6.280 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-45 | xgrammar_any_order | final_token_incomplete | 76.827 | 64.725 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-45 | llguidance | valid | 17.926 | 6.295 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-45 | ours | context_limit | 176.413 | 164.308 | 32958 tokens exceed context 32768 |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-01 | unconstrained | valid | 6.965 | 0.939 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-01 | xgrammar | valid | 6.462 | 0.589 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-01 | xgrammar_any_order | valid | 6.557 | 0.591 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-01 | llguidance | valid | 6.598 | 0.596 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-01 | ours | valid | 15.604 | 8.364 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-02 | unconstrained | valid | 5.969 | 0.925 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-02 | xgrammar | valid | 5.895 | 0.884 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-02 | xgrammar_any_order | valid | 5.862 | 0.848 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-02 | llguidance | valid | 5.901 | 0.871 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-02 | ours | valid | 6.612 | 1.385 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-03 | unconstrained | valid | 4.273 | 0.476 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-03 | xgrammar | final_token_incomplete | 68.896 | 65.037 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-03 | xgrammar_any_order | valid | 4.249 | 0.369 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-03 | llguidance | final_token_incomplete | 68.118 | 64.314 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-03 | ours | valid | 5.055 | 0.639 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-04 | unconstrained | valid | 4.819 | 0.394 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-04 | xgrammar | valid | 4.951 | 0.443 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-04 | xgrammar_any_order | valid | 4.951 | 0.443 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-04 | llguidance | valid | 4.883 | 0.465 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-04 | ours | valid | 6.938 | 1.475 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-05 | unconstrained | schema_invalid | 26.865 | 16.024 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-05 | xgrammar | valid | 18.388 | 7.508 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-05 | xgrammar_any_order | schema_invalid | 27.144 | 16.267 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-05 | llguidance | valid | 18.365 | 7.456 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-05 | ours | valid | 32.314 | 20.816 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-06 | unconstrained | valid | 6.266 | 0.538 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-06 | xgrammar | valid | 6.429 | 0.603 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-06 | xgrammar_any_order | valid | 6.264 | 0.462 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-06 | llguidance | valid | 6.339 | 0.600 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-06 | ours | valid | 7.478 | 0.761 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-07 | unconstrained | schema_invalid | 3.583 | 0.825 | type |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-07 | xgrammar | valid | 3.435 | 0.591 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-07 | xgrammar_any_order | valid | 3.094 | 0.272 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-07 | llguidance | valid | 3.369 | 0.581 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-07 | ours | valid | 4.864 | 1.003 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-08 | unconstrained | valid | 5.438 | 1.171 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-08 | xgrammar | valid | 5.217 | 0.901 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-08 | xgrammar_any_order | valid | 5.674 | 0.865 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-08 | llguidance | valid | 5.128 | 0.888 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-08 | ours | valid | 6.371 | 1.514 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-09 | unconstrained | valid | 9.618 | 1.180 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-09 | xgrammar | valid | 9.638 | 1.207 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-09 | xgrammar_any_order | schema_invalid | 9.450 | 0.998 | anyOf |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-09 | llguidance | valid | 9.804 | 1.246 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-09 | ours | valid | 10.635 | 1.590 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-10 | unconstrained | schema_invalid | 33.114 | 25.898 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-10 | xgrammar | valid | 12.347 | 4.591 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-10 | xgrammar_any_order | schema_invalid | 34.108 | 26.393 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-10 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-10 | ours | compile_rejection | 0.013 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/identity/properties/installTargets', 'message': 'Canonical record must be closed'} |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-11 | unconstrained | valid | 4.818 | 0.648 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-11 | xgrammar | valid | 4.408 | 0.223 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-11 | xgrammar_any_order | valid | 4.380 | 0.223 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-11 | llguidance | valid | 4.361 | 0.224 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-11 | ours | valid | 5.502 | 0.721 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-12 | unconstrained | json_malformed | 46.771 | 42.330 | Invalid JSON: Expecting ',' delimiter: line 3 column 1 (char 3405) |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-12 | xgrammar | valid | 47.269 | 42.836 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-12 | xgrammar_any_order | valid | 46.811 | 42.416 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-12 | llguidance | valid | 46.534 | 42.141 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-12 | ours | valid | 6.867 | 2.382 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-13 | unconstrained | valid | 7.645 | 0.685 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-13 | xgrammar | valid | 7.716 | 0.616 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-13 | xgrammar_any_order | valid | 7.674 | 0.620 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-13 | llguidance | valid | 7.643 | 0.618 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-13 | ours | valid | 9.278 | 1.337 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-14 | unconstrained | valid | 2.716 | 0.342 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-14 | xgrammar | valid | 2.582 | 0.164 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-14 | xgrammar_any_order | valid | 2.537 | 0.164 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-14 | llguidance | valid | 2.550 | 0.175 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-14 | ours | valid | 3.204 | 0.224 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-15 | unconstrained | schema_invalid | 12.767 | 1.809 | required |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-15 | xgrammar | valid | 13.375 | 2.368 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-15 | xgrammar_any_order | final_token_incomplete | 75.276 | 64.261 | final_token_budget |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-15 | llguidance | valid | 13.324 | 2.404 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-15 | ours | valid | 12.131 | 0.594 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-16 | unconstrained | valid | 13.707 | 4.323 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-16 | xgrammar | valid | 13.712 | 4.216 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-16 | xgrammar_any_order | valid | 13.772 | 4.254 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-16 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-16 | ours | context_limit | 129.296 | 119.218 | 34009 tokens exceed context 32768 |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-17 | unconstrained | valid | 15.969 | 4.377 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-17 | xgrammar | valid | 16.184 | 4.479 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-17 | xgrammar_any_order | valid | 16.284 | 4.516 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-17 | llguidance | valid | 16.101 | 4.458 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-17 | ours | valid | 17.278 | 5.149 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-18 | unconstrained | schema_invalid | 9.611 | 1.489 | type |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-18 | xgrammar | valid | 8.987 | 0.867 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-18 | xgrammar_any_order | valid | 8.960 | 0.879 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-18 | llguidance | valid | 8.944 | 0.884 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-18 | ours | valid | 10.026 | 1.845 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-19 | unconstrained | valid | 21.042 | 4.609 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-19 | xgrammar | valid | 20.951 | 4.561 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-19 | xgrammar_any_order | valid | 21.032 | 4.571 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-19 | llguidance | valid | 20.811 | 4.522 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-19 | ours | valid | 46.604 | 29.640 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-20 | unconstrained | json_malformed | 16.456 | 10.437 | Invalid JSON: Extra data: line 68 column 1 (char 2008) |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-20 | xgrammar | valid | 6.793 | 0.733 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-20 | xgrammar_any_order | valid | 6.780 | 0.726 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-20 | llguidance | valid | 6.809 | 0.730 |  |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-control-20 | ours | valid | 7.733 | 0.645 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-10 | unconstrained | valid | 30.998 | 11.395 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-10 | xgrammar | valid | 25.302 | 5.912 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-10 | xgrammar_any_order | final_token_incomplete | 121.909 | 102.534 | final_token_budget |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-10 | llguidance | valid | 25.069 | 5.725 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-10 | ours | runtime_error | 128.277 | 106.889 | {'status': 'error', 'message': 'Excluded wire outside base domain'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-25 | unconstrained | valid | 27.300 | 13.302 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-25 | xgrammar | valid | 24.822 | 10.660 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-25 | xgrammar_any_order | valid | 24.733 | 10.583 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-25 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["propertyNames"] |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-25 | ours | compile_rejection | 0.008 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/definitions/ExtensionPrimitiveValue', 'message': 'Same-instance applicator composition is outside the initial policy'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-26 | unconstrained | valid | 17.593 | 8.229 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-26 | xgrammar | json_malformed | 18.056 | 8.200 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-26 | xgrammar_any_order | valid | 17.692 | 8.109 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-26 | llguidance | valid | 16.375 | 6.880 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-26 | ours | runtime_error | 23.174 | 12.607 | {'status': 'error', 'message': 'Excluded wire outside base domain'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-27 | unconstrained | schema_invalid | 45.587 | 26.582 | type |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-27 | xgrammar | valid | 59.395 | 37.934 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-27 | xgrammar_any_order | valid | 59.224 | 37.950 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-27 | llguidance | valid | 56.822 | 37.817 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-27 | ours | runtime_error | 48.238 | 24.517 | {'status': 'error', 'message': 'Excluded wire outside base domain'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-28 | unconstrained | valid | 19.884 | 9.976 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-28 | xgrammar | valid | 19.659 | 10.130 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-28 | xgrammar_any_order | valid | 19.711 | 10.154 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-28 | llguidance | valid | 19.511 | 10.037 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-28 | ours | valid | 21.608 | 10.595 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-29 | unconstrained | valid | 21.838 | 4.651 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-29 | xgrammar | valid | 19.392 | 2.170 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-29 | xgrammar_any_order | valid | 23.242 | 6.020 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-29 | llguidance | valid | 19.349 | 2.135 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-29 | ours | valid | 421.903 | 403.688 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-30 | unconstrained | schema_invalid | 19.118 | 6.325 | anyOf |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-30 | xgrammar | valid | 14.703 | 1.721 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-30 | xgrammar_any_order | valid | 14.776 | 1.742 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-30 | llguidance | compile_rejection | 0.003 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/host |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-30 | ours | compile_rejection | 0.049 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/cacheManagers/items/properties/handles/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key pa |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-31 | unconstrained | valid | 27.715 | 13.655 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-31 | xgrammar | valid | 35.129 | 19.243 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-31 | xgrammar_any_order | valid | 28.957 | 13.089 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-31 | llguidance | compile_rejection | 0.003 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/dataItem |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-31 | ours | compile_rejection | 0.041 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/data/items', 'message': 'oneOf branches lack a proved type, required-tag or closed-key partition'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-32 | unconstrained | valid | 30.639 | 20.314 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-32 | xgrammar | valid | 30.243 | 19.966 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-32 | xgrammar_any_order | valid | 30.604 | 20.095 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-32 | llguidance | valid | 30.711 | 20.361 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-32 | ours | valid | 77.440 | 63.390 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-33 | unconstrained | schema_invalid | 20.762 | 5.637 | additionalProperties |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-33 | xgrammar | valid | 18.935 | 3.124 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-33 | xgrammar_any_order | json_malformed | 23.997 | 8.395 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-33 | llguidance | valid | 18.176 | 3.101 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-33 | ours | compile_rejection | 1.654 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-34 | unconstrained | valid | 18.597 | 4.795 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-34 | xgrammar | valid | 16.522 | 2.597 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-34 | xgrammar_any_order | valid | 16.516 | 2.565 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-34 | llguidance | valid | 16.257 | 2.525 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-34 | ours | compile_rejection | 1.697 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/redirects/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-35 | unconstrained | valid | 12.611 | 4.368 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-35 | xgrammar | valid | 13.348 | 4.963 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-35 | xgrammar_any_order | final_token_incomplete | 109.990 | 101.776 | final_token_budget |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-35 | llguidance | valid | 12.409 | 4.251 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-35 | ours | valid | 12.376 | 2.946 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-12 | unconstrained | schema_invalid | 39.650 | 24.103 | additionalProperties |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-12 | xgrammar | valid | 39.670 | 22.883 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-12 | xgrammar_any_order | valid | 39.593 | 22.932 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-12 | llguidance | valid | 41.380 | 22.659 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-12 | ours | valid | 263.960 | 247.807 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-20 | unconstrained | valid | 16.791 | 6.456 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-20 | xgrammar | valid | 18.063 | 6.985 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-20 | xgrammar_any_order | valid | 18.078 | 7.026 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-20 | llguidance | valid | 17.305 | 6.925 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-20 | ours | valid | 32.167 | 20.981 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-36 | unconstrained | valid | 18.144 | 6.578 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-36 | xgrammar | schema_invalid | 17.591 | 4.909 | oneOf |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-36 | xgrammar_any_order | schema_invalid | 17.474 | 4.892 | oneOf |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-36 | llguidance | compile_rejection | 0.002 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf   while processing json-schema:///#/definitions/menus/menuL0 |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-36 | ours | compile_rejection | 0.012 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/menu/properties/entries/additionalItems', 'message': 'Keyword not implemented in finite slice'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-37 | unconstrained | valid | 21.617 | 10.756 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-37 | xgrammar | valid | 24.416 | 9.533 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-37 | xgrammar_any_order | valid | 24.311 | 9.557 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-37 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-37 | ours | compile_rejection | 0.008 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/fields/items/anyOf/10/properties/constraints/properties/enum/oneOf/1', 'message': 'Unique item domains containing arrays ar |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-38 | unconstrained | valid | 86.011 | 35.563 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-38 | xgrammar | final_token_incomplete | 165.561 | 111.474 | final_token_budget |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-38 | xgrammar_any_order | final_token_incomplete | 165.536 | 111.574 | final_token_budget |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-38 | llguidance | valid | 66.364 | 16.568 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-38 | ours | compile_rejection | 0.093 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/definitions/Trigger/definitions/action/anyOf/6/properties/fnParams/items/anyOf/1/properties/symbolExpression/pattern', 'message': 'Ba |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-39 | unconstrained | pending | — | — | Worker stopped during independent scoring; no immutable final record exists. This is not a model-validity result. |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-39 | xgrammar | validator_error | 47.869 | 22.530 | ECMAScript pattern oracle failed: [eval]:3     const regexp = new RegExp(pattern, "uy");                    ^  SyntaxError: Invalid regular expression: /^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$/: Invalid esc |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-39 | xgrammar_any_order | validator_error | 47.585 | 22.429 | ECMAScript pattern oracle failed: [eval]:3     const regexp = new RegExp(pattern, "uy");                    ^  SyntaxError: Invalid regular expression: /^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$/: Invalid esc |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-39 | llguidance | compile_rejection | 0.002 | 0.000 | Unimplemented keys: ["if", "then"] |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-39 | ours | compile_rejection | 0.021 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/cluster', 'message': 'Applicator sibling intersection pending'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-40 | unconstrained | valid | 42.661 | 31.771 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-40 | xgrammar | valid | 38.584 | 23.950 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-40 | xgrammar_any_order | valid | 41.075 | 26.421 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-40 | llguidance | compile_rejection | 0.006 | 0.000 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-40 | ours | compile_rejection | 0.574 | 0.000 | {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION', 'path': '#/properties/input/oneOf/0/properties/message/properties/image/properties/sbom_info', 'message': 'oneOf branches lack a proved type, req |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-41 | unconstrained | valid | 10.916 | 5.166 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-41 | xgrammar | valid | 12.722 | 6.277 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-41 | xgrammar_any_order | valid | 18.996 | 12.593 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-41 | llguidance | valid | 11.973 | 6.228 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-41 | ours | deadline | 600.171 | 593.626 | request_deadline |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-42 | unconstrained | valid | 29.436 | 15.854 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-42 | xgrammar | valid | 30.098 | 16.356 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-42 | xgrammar_any_order | valid | 30.030 | 16.298 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-42 | llguidance | compile_rejection | 0.002 | 0.000 | Unimplemented keys: ["if", "then"] |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-42 | ours | context_limit | 143.734 | 88.652 | 34016 tokens exceed context 32768 |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-43 | unconstrained | valid | 44.962 | 14.420 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-43 | xgrammar | valid | 52.578 | 21.866 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-43 | xgrammar_any_order | json_malformed | 53.212 | 22.481 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-43 | llguidance | valid | 52.360 | 21.830 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-43 | ours | final_token_incomplete | 313.716 | 280.826 | DOCUMENT_TOKEN_LIMIT_EXCEEDED |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-44 | unconstrained | schema_invalid | 59.385 | 27.901 | required |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-44 | xgrammar | schema_invalid | 62.933 | 29.746 | required |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-44 | xgrammar_any_order | valid | 63.940 | 30.734 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-44 | llguidance | compile_rejection | 0.003 | 0.000 | Unimplemented keys: ["if", "then"] |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-44 | ours | compile_rejection | 0.797 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/events/items', 'message': 'Applicator sibling intersection pending'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-45 | unconstrained | valid | 22.665 | 7.582 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-45 | xgrammar | valid | 24.862 | 7.526 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-45 | xgrammar_any_order | valid | 26.065 | 8.705 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-45 | llguidance | valid | 22.599 | 7.495 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-45 | ours | valid | 109.547 | 93.619 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-01 | unconstrained | valid | 8.219 | 1.319 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-01 | xgrammar | valid | 7.576 | 0.625 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-01 | xgrammar_any_order | valid | 7.508 | 0.622 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-01 | llguidance | valid | 7.489 | 0.622 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-01 | ours | valid | 64.381 | 55.735 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-02 | unconstrained | valid | 6.340 | 1.299 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-02 | xgrammar | valid | 6.011 | 0.990 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-02 | xgrammar_any_order | valid | 5.935 | 0.917 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-02 | llguidance | valid | 5.985 | 0.986 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-02 | ours | valid | 7.687 | 2.256 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-03 | unconstrained | valid | 5.321 | 0.606 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-03 | xgrammar | valid | 5.337 | 0.520 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-03 | xgrammar_any_order | valid | 5.335 | 0.519 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-03 | llguidance | valid | 5.247 | 0.526 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-03 | ours | valid | 6.860 | 1.326 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-04 | unconstrained | valid | 5.282 | 0.701 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-04 | xgrammar | json_malformed | 7.948 | 3.228 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-04 | xgrammar_any_order | valid | 4.973 | 0.244 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-04 | llguidance | json_malformed | 7.783 | 3.202 | Invalid JSON: MODEL_OUTPUT_INVALID: duplicate key |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-04 | ours | valid | 6.636 | 0.775 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-05 | unconstrained | valid | 16.019 | 7.813 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-05 | xgrammar | valid | 17.874 | 9.603 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-05 | xgrammar_any_order | valid | 17.914 | 9.570 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-05 | llguidance | valid | 17.755 | 9.551 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-05 | ours | valid | 57.452 | 48.368 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-06 | unconstrained | valid | 5.493 | 0.679 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-06 | xgrammar | valid | 5.334 | 0.338 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-06 | xgrammar_any_order | valid | 5.282 | 0.314 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-06 | llguidance | valid | 5.156 | 0.336 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-06 | ours | valid | 7.105 | 1.010 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-07 | unconstrained | valid | 6.907 | 0.684 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-07 | xgrammar | valid | 6.833 | 0.459 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-07 | xgrammar_any_order | valid | 6.697 | 0.319 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-07 | llguidance | valid | 6.676 | 0.456 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-07 | ours | valid | 13.413 | 5.932 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-08 | unconstrained | valid | 7.065 | 1.437 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-08 | xgrammar | valid | 6.739 | 0.990 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-08 | xgrammar_any_order | valid | 6.829 | 1.079 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-08 | llguidance | valid | 6.609 | 0.988 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-08 | ours | valid | 8.911 | 2.492 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-09 | unconstrained | valid | 8.240 | 1.677 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-09 | xgrammar | valid | 8.080 | 1.466 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-09 | xgrammar_any_order | valid | 8.181 | 1.576 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-09 | llguidance | valid | 8.239 | 1.683 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-09 | ours | valid | 9.195 | 1.823 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-10 | unconstrained | valid | 14.690 | 4.969 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-10 | xgrammar | valid | 16.348 | 4.984 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-10 | xgrammar_any_order | valid | 16.373 | 5.028 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-10 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-10 | ours | compile_rejection | 0.015 | 0.000 | {'status': 'error', 'code': 'CONSTRUCTION_UNAVAILABLE', 'path': '#/properties/identity/properties/installTargets', 'message': 'Canonical record must be closed'} |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-11 | unconstrained | valid | 6.930 | 0.360 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-11 | xgrammar | valid | 7.185 | 0.512 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-11 | xgrammar_any_order | valid | 7.170 | 0.503 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-11 | llguidance | valid | 7.078 | 0.503 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-11 | ours | valid | 8.461 | 1.057 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-12 | unconstrained | valid | 5.233 | 1.695 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-12 | xgrammar | valid | 5.265 | 1.700 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-12 | xgrammar_any_order | valid | 5.246 | 1.700 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-12 | llguidance | valid | 5.229 | 1.693 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-12 | ours | valid | 176.278 | 172.413 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-13 | unconstrained | valid | 7.440 | 1.508 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-13 | xgrammar | valid | 7.096 | 0.992 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-13 | xgrammar_any_order | valid | 7.090 | 0.992 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-13 | llguidance | valid | 6.932 | 0.984 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-13 | ours | valid | 8.811 | 1.588 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-14 | unconstrained | valid | 3.891 | 0.374 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-14 | xgrammar | valid | 3.786 | 0.217 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-14 | xgrammar_any_order | valid | 3.762 | 0.216 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-14 | llguidance | valid | 3.753 | 0.222 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-14 | ours | valid | 4.760 | 0.405 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-15 | unconstrained | valid | 12.393 | 3.152 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-15 | xgrammar | valid | 12.655 | 3.093 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-15 | xgrammar_any_order | valid | 12.717 | 3.077 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-15 | llguidance | valid | 12.310 | 3.070 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-15 | ours | valid | 10.968 | 0.919 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-16 | unconstrained | valid | 15.892 | 7.169 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-16 | xgrammar | valid | 15.947 | 6.857 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-16 | xgrammar_any_order | valid | 15.166 | 6.080 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-16 | llguidance | compile_rejection | 0.001 | 0.000 | Unimplemented keys: ["uniqueItems"] |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-16 | ours | valid | 31.586 | 21.900 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-17 | unconstrained | valid | 14.806 | 5.976 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-17 | xgrammar | valid | 15.170 | 5.908 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-17 | xgrammar_any_order | valid | 15.164 | 5.924 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-17 | llguidance | valid | 14.723 | 5.885 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-17 | ours | valid | 19.752 | 10.070 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-18 | unconstrained | valid | 6.482 | 0.886 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-18 | xgrammar | valid | 6.438 | 0.801 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-18 | xgrammar_any_order | valid | 6.448 | 0.804 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-18 | llguidance | valid | 6.392 | 0.798 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-18 | ours | valid | 6.803 | 0.866 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-19 | unconstrained | valid | 16.042 | 3.902 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-19 | xgrammar | valid | 15.918 | 3.748 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-19 | xgrammar_any_order | valid | 15.900 | 3.758 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-19 | llguidance | final_token_incomplete | 110.344 | 98.217 | final_token_budget |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-19 | ours | valid | 23.874 | 10.932 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-20 | unconstrained | valid | 9.539 | 1.410 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-20 | xgrammar | valid | 9.756 | 1.492 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-20 | xgrammar_any_order | valid | 9.749 | 1.492 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-20 | llguidance | valid | 9.619 | 1.487 |  |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-control-20 | ours | valid | 11.494 | 2.111 |  |

Manifest SHA-256: `3bbec1f8520f1a300e68cfddb27aedf424caadf40d3ede4e4fc5a652e7ffa1ae`
Frozen snapshot SHA-256: `5eb645a425309b717d0f7adcf7f2117134c67253b72a5d67ae194e7f7eeecfbc`

The JSON report retains exact outputs, complete validation errors, individual artifact hashes and per-attempt protocol metadata. No historical scores are inherited.
