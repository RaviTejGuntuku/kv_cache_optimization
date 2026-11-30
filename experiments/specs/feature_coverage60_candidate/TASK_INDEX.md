# Task index: 60 externally sourced extraction tasks

`R` = actual XGrammar compilation rejection; `U` = XGrammar accepts a separately tested invalid document; `C` = shared-coverage control. These are CPU diagnostics, not model outcomes.

All 60 compile and prepare in our system. The Clearbit numeric-ID caveat is explicitly recorded.

| Task | Source | Contrast | Activated features | Inspect |
|---|---|---|---|---|
| benchson_test-sp_18_Normalized | benchson_test | R | maximum, minimum | [schema + source + instances](cases/benchson_test-sp_18_Normalized.json) |
| benchson_train-o19187 | benchson_train | R | closed_object, maxLength, maximum, minItems, minLength, minimum | [schema + source + instances](cases/benchson_train-o19187.json) |
| benchson_train-sp_332_Normalized | benchson_train | U | closed_object, maxLength, minItems, pattern | [schema + source + instances](cases/benchson_train-sp_332_Normalized.json) |
| mdonigian-eval-042 | mdonigian | U | closed_object, maximum, minItems, minimum, pattern, uniqueItems_scalars | [schema + source + instances](cases/mdonigian-eval-042.json) |
| mdonigian-eval-052 | mdonigian | U | closed_object, maxItems, maximum, minItems, minimum, pattern, uniqueItems_scalars | [schema + source + instances](cases/mdonigian-eval-052.json) |
| mdonigian-eval-063 | mdonigian | U | closed_object, enum, maxItems, maximum, minItems, minimum, pattern, uniqueItems_scalars | [schema + source + instances](cases/mdonigian-eval-063.json) |
| mdonigian-eval-219 | mdonigian | U | enum, maxItems, maximum, minItems, minLength, minimum, pattern, uniqueItems_scalars | [schema + source + instances](cases/mdonigian-eval-219.json) |
| mdonigian-eval-253 | mdonigian | U | conditional_then | [schema + source + instances](cases/mdonigian-eval-253.json) |
| mdonigian-eval-255 | mdonigian | U | conditional_then | [schema + source + instances](cases/mdonigian-eval-255.json) |
| mdonigian-eval-262 | mdonigian | U | closed_object, conditional_then, enum, minItems, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-262.json) |
| mdonigian-eval-269 | mdonigian | U | conditional_then, enum, maximum, minItems, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-269.json) |
| mdonigian-eval-272 | mdonigian | U | anyOf, closed_object, conditional_then, enum, maximum, minimum, uniqueItems_scalars | [schema + source + instances](cases/mdonigian-eval-272.json) |
| mdonigian-eval-274 | mdonigian | U | conditional_then, enum, maximum, minItems, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-274.json) |
| mdonigian-eval-276 | mdonigian | U | allOf, conditional_then, enum, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-276.json) |
| mdonigian-eval-283 | mdonigian | U | closed_object, conditional_else, conditional_then, enum, maximum, minimum, pattern, static_local_ref | [schema + source + instances](cases/mdonigian-eval-283.json) |
| mdonigian-eval-284 | mdonigian | U | anyOf, closed_object, conditional_then, enum, maximum, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-284.json) |
| mdonigian-eval-285 | mdonigian | U | closed_object, conditional_then, enum, maximum, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-285.json) |
| mdonigian-eval-291 | mdonigian | U | conditional_then, enum, maxItems, maximum, minItems, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-291.json) |
| mdonigian-eval-293 | mdonigian | U | closed_object, conditional_then, enum, maximum, minimum, pattern, static_local_ref | [schema + source + instances](cases/mdonigian-eval-293.json) |
| mdonigian-eval-296 | mdonigian | U | allOf, conditional_else, conditional_then, enum, maximum, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-296.json) |
| mdonigian-eval-304 | mdonigian | U | closed_object, conditional_then, enum, minItems, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-304.json) |
| mdonigian-eval-319 | mdonigian | U | conditional_then | [schema + source + instances](cases/mdonigian-eval-319.json) |
| mdonigian-eval-342 | mdonigian | U | closed_object, enum, maxItems, maximum, minItems, minimum, multipleOf, pattern, uniqueItems_scalars | [schema + source + instances](cases/mdonigian-eval-342.json) |
| mdonigian-eval-361 | mdonigian | U | closed_object, enum, maximum, minimum, multipleOf, pattern | [schema + source + instances](cases/mdonigian-eval-361.json) |
| mdonigian-eval-369 | mdonigian | U | closed_object, enum, maximum, minimum, multipleOf, pattern | [schema + source + instances](cases/mdonigian-eval-369.json) |
| mdonigian-eval-386 | mdonigian | U | closed_object, enum, maxItems, maximum, minItems, minimum, multipleOf, pattern | [schema + source + instances](cases/mdonigian-eval-386.json) |
| mdonigian-eval-392 | mdonigian | U | closed_object, enum, maxLength, maximum, minItems, minimum, multipleOf, pattern, uniqueItems_records | [schema + source + instances](cases/mdonigian-eval-392.json) |
| mdonigian-eval-402 | mdonigian | U | closed_object, maxItems, maximum, minItems, minimum, multipleOf, pattern, uniqueItems_scalars | [schema + source + instances](cases/mdonigian-eval-402.json) |
| mdonigian-eval-452 | mdonigian | U | closed_object, enum, maximum, minimum, multipleOf, pattern | [schema + source + instances](cases/mdonigian-eval-452.json) |
| mdonigian-eval-478 | mdonigian | U | closed_object, enum, maxLength, maximum, minItems, minLength, minimum, multipleOf, pattern, uniqueItems_records | [schema + source + instances](cases/mdonigian-eval-478.json) |
| benchson_train-sp_353_Normalized | benchson_train | C | closed_object, enum, maxProperties, maximum, minLength, minProperties, minimum, oneOf, pattern | [schema + source + instances](cases/benchson_train-sp_353_Normalized.json) |
| benchson_train-o61781 | benchson_train | C | closed_object, enum, maximum, minItems, minLength, minimum, oneOf, pattern, patternProperties | [schema + source + instances](cases/benchson_train-o61781.json) |
| benchson_train-o89496 | benchson_train | C | allOf, anyOf, closed_object, exclusiveMinimum, minimum, static_local_ref | [schema + source + instances](cases/benchson_train-o89496.json) |
| benchson_test-kb_899_Normalized | benchson_test | C | enum, oneOf, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_test-kb_899_Normalized.json) |
| mdonigian-eval-286 | mdonigian | C | closed_object, conditional_then, const, enum, maximum, minItems, minLength, minimum, oneOf, pattern | [schema + source + instances](cases/mdonigian-eval-286.json) |
| benchson_train-ctfd | benchson_train | C | closed_object, enum, oneOf, static_local_ref | [schema + source + instances](cases/benchson_train-ctfd.json) |
| benchson_train-o76577 | benchson_train | C | anyOf, closed_object, enum, maximum, minLength, minimum, oneOf, static_local_ref | [schema + source + instances](cases/benchson_train-o76577.json) |
| benchson_train-sp_310_Normalized | benchson_train | C | closed_object, enum, minLength, minProperties, oneOf, pattern, patternProperties | [schema + source + instances](cases/benchson_train-sp_310_Normalized.json) |
| benchson_train-sp_375_Normalized | benchson_train | C | closed_object, enum, maxLength, minimum, oneOf | [schema + source + instances](cases/benchson_train-sp_375_Normalized.json) |
| benchson_train-kb_529_Normalized | benchson_train | C | enum, oneOf, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_train-kb_529_Normalized.json) |
| benchson_train-o6344 | benchson_train | C | anyOf, closed_object, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_train-o6344.json) |
| benchson_train-o6345 | benchson_train | C | anyOf, closed_object, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_train-o6345.json) |
| benchson_train-o6346 | benchson_train | C | anyOf, closed_object, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_train-o6346.json) |
| benchson_train-o6347 | benchson_train | C | anyOf, closed_object, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_train-o6347.json) |
| benchson_train-o83357 | benchson_train | C | enum, minItems, minLength, oneOf | [schema + source + instances](cases/benchson_train-o83357.json) |
| benchson_train-o83838 | benchson_train | C | closed_object, oneOf, patternProperties, static_local_ref | [schema + source + instances](cases/benchson_train-o83838.json) |
| benchson_train-kb_556_Normalized | benchson_train | C | oneOf, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_train-kb_556_Normalized.json) |
| benchson_train-kb_603_Normalized | benchson_train | C | oneOf, static_local_ref, typed_additionalProperties | [schema + source + instances](cases/benchson_train-kb_603_Normalized.json) |
| benchson_train-o39137 | benchson_train | C | closed_object, oneOf, static_local_ref | [schema + source + instances](cases/benchson_train-o39137.json) |
| benchson_test-kb_451_Normalized | benchson_test | C | oneOf, static_local_ref | [schema + source + instances](cases/benchson_test-kb_451_Normalized.json) |
| benchson_train-o39256 | benchson_train | C | patternProperties | [schema + source + instances](cases/benchson_train-o39256.json) |
| mdonigian-eval-324 | mdonigian | C | anyOf, closed_object, conditional_then, const, enum, maximum, minItems, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-324.json) |
| mdonigian-eval-058 | mdonigian | C | closed_object, enum, maxItems, maximum, minItems, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-058.json) |
| mdonigian-eval-290 | mdonigian | C | closed_object, const, enum, maximum, minimum, oneOf, pattern | [schema + source + instances](cases/mdonigian-eval-290.json) |
| mdonigian-eval-460 | mdonigian | C | closed_object, enum, maximum, minItems, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-460.json) |
| mdonigian-eval-120 | mdonigian | C | closed_object, enum, minItems, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-120.json) |
| mdonigian-eval-267 | mdonigian | C | const, enum, maxItems, minItems, minimum, oneOf | [schema + source + instances](cases/mdonigian-eval-267.json) |
| mdonigian-eval-277 | mdonigian | C | closed_object, const, enum, minimum, oneOf, pattern | [schema + source + instances](cases/mdonigian-eval-277.json) |
| mdonigian-eval-462 | mdonigian | C | closed_object, enum, maximum, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-462.json) |
| mdonigian-eval-140 | mdonigian | C | closed_object, maximum, minLength, minimum, pattern | [schema + source + instances](cases/mdonigian-eval-140.json) |
