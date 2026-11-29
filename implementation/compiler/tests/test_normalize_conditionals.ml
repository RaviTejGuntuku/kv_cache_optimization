let normalized text = Normalize.schema (Schema.decode "#" (Json.from_string text))
let fields value = Schema.assertions "#" value
let () =
  let tautology = normalized {|{
    "type":"object","properties":{"xs":{"type":"array"}},
    "allOf":[{"if":{"properties":{"xs":{"contains":{"const":1}}}},
              "then":{"properties":{"xs":{}}}}]
  }|} |> fields in
  assert (tautology.condition = None);
  assert (tautology.applicators = []);
  (* A consequence that actually requires a key must remain. *)
  let required = normalized {|{
    "type":"object","properties":{"xs":{"type":"array"}},
    "if":{"properties":{"xs":{"contains":{"const":1}}}},
    "then":{"required":["answer"]}
  }|} |> fields in
  assert (required.condition <> None);
  (* The guard evaluates an otherwise undeclared key. Removing it would change
     the language seen by unevaluatedProperties, even on an enclosing scope. *)
  let annotation = normalized {|{
    "type":"object","properties":{"xs":{}},
    "if":{"properties":{"other":{}}},"then":{}
  }|} |> fields in
  assert (annotation.condition <> None);
  let closure = normalized {|{
    "type":"object","properties":{"xs":{}},
    "if":{"properties":{"xs":{"type":"array"}}},"then":{},
    "unevaluatedProperties":false
  }|} |> fields in
  assert (closure.condition = None);
  assert (closure.additional_properties = Some Schema.False);
  (* A potentially failing else is not a tautology. *)
  let alternative = normalized {|{
    "type":"object","properties":{"xs":{}},
    "if":{"properties":{"xs":{"type":"array"}}},"then":{},"else":false
  }|} |> fields in
  assert (alternative.condition <> None)
