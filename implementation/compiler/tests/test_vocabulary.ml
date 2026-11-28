let decode text = Schema.decode "#" (Json.from_string text)
let rejected code text =
  try ignore (decode text); false
  with Diagnostic.Failure_code (actual, _, _) -> actual = code
let () =
  let value = decode {|{"type":"string","$vocabulary":{
    "https://json-schema.org/draft/2020-12/vocab/core":true,
    "https://json-schema.org/draft/2020-12/vocab/format-annotation":true,
    "https://example.com/optional":false}}|} in
  assert (not (Schema.has "$vocabulary" (Schema.assertions "#" value)));
  assert (rejected Diagnostic.Unsupported_feature {|{"$vocabulary":{
    "https://json-schema.org/draft/2020-12/vocab/format-assertion":true}}|});
  assert (rejected Diagnostic.Unsupported_feature {|{"$vocabulary":{
    "https://example.com/required":true}}|});
  assert (rejected Diagnostic.Invalid_schema {|{"$vocabulary":{"relative":false}}|});
  assert (rejected Diagnostic.Invalid_schema {|{"$vocabulary":{"https://example.com/v":1}}|});
  assert (rejected Diagnostic.Invalid_schema {|{"$vocabulary":[]}|})
