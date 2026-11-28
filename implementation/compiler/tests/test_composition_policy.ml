let accepts text =
  try
    Composition_policy.check ~legacy:false
      (Resolve.reference_graph (Json.from_string text));
    true
  with Diagnostic.Failure_code (Diagnostic.Unsupported_combination, _, _) ->
    false

let () =
  assert (
    accepts
      {|{"allOf":[{"anyOf":[{"const":"a"},{"const":"b"}]},{"type":"string"}]}|});
  assert (
    not
      (accepts
         {|{
    "$defs":{"choice":{"anyOf":[{"const":"a"},{"const":"b"}]}},
    "allOf":[{"$ref":"#/$defs/choice"},{"$ref":"#/$defs/choice"}]
  }|}));
  assert (
    accepts
      {|{
    "$defs":{"choice":{"anyOf":[{"const":"a"},{"const":"b"}]}},
    "properties":{"x":{"$ref":"#/$defs/choice"},"y":{"$ref":"#/$defs/choice"}}
  }|});
  assert (
    accepts
      {|{
    "$defs":{"choice":{"anyOf":[{"const":"a"},{"const":"bb"}]}},
    "$ref":"#/$defs/choice","minLength":2
  }|});
  assert (
    not
      (accepts
         {|{
    "$defs":{"choice":{"anyOf":[{"const":"a"},{"const":"bb"}]}},
    "$ref":"#/$defs/choice","anyOf":[{"const":"a"},{"const":"c"}]
  }|}));
  assert (
    accepts
      {|{
    "oneOf":[{"type":"string"},{"type":"object","anyOf":[{"required":["x"]},{"required":["y"]}]}]
  }|})
