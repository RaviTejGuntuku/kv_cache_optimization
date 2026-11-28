let compile text =
  Lower.compile ~max_output_bytes:1024 "#"
    (Schema.decode "#" (Json.from_string text))
let rejected text =
  try ignore (compile text); false
  with Diagnostic.Failure_code (Diagnostic.Construction_unavailable, _, _) -> true
let () =
  ignore (compile {|{"anyOf":[{"type":"string"},{"type":"object"}],
                     "additionalProperties":true}|});
  (* Keep the declaration in the AST: enclosing closure relies on its evaluated
     property annotation even though its assertion is unrestricted. *)
  let schema = Schema.decode "#" (Json.from_string
      {|{"anyOf":[{"type":"object"},{"type":"string"}],"additionalProperties":true}|}) in
  assert (Static_evaluation.object_keys schema = Static_evaluation.All_keys);
  assert (rejected {|{"anyOf":[{"type":"string"},{"type":"object"}],
                      "additionalProperties":false}|});
  assert (rejected {|{"anyOf":[{"type":"string"},{"type":"object"}],
                      "additionalProperties":{"type":"number"}}|})
