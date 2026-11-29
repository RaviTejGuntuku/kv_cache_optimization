let normalized text = Normalize.schema (Schema.decode "#" (Json.from_string text))
let types text = (Schema.assertions "#" (normalized text)).types
let plan text = Lower.compile ~max_output_bytes:8192 "#" (normalized text)
let compiled text = Emit.plan (plan text)
let alternatives text = match (plan text).Plan.node with
  | Plan.Union branches -> List.map (fun branch -> Emit.plan branch.Plan.alternative)
      (Plan.Nonempty.to_list branches)
  | _ -> failwith "Expected disjoint choice"
let invalid text =
  try ignore (normalized text); false
  with Diagnostic.Failure_code (Diagnostic.Invalid_schema, _, _) -> true
let () =
  assert (types {|{"type":["string"]}|} = Some (Schema.Single Schema.String));
  assert (types {|{"type":["array"]}|} = Some (Schema.Single Schema.Array));
  assert (types {|{"type":["string","null"]}|}
          = Some (Schema.Union [ Schema.String; Schema.Null ]));
  assert (invalid {|{"type":[]}|});
  assert (invalid {|{"type":["string","string"]}|});
  assert (invalid {|{"type":["unknown"]}|});
  assert (compiled {|{"type":["string"],"maxLength":3}|}
          = compiled {|{"type":"string","maxLength":3}|});
  (* Preserve the original schema in model-facing option descriptions; only
     executable branch constructors must coincide. *)
  assert (alternatives {|{"oneOf":[{"type":["string"]},{"type":"array","items":{"type":"string"}}]}|}
          = alternatives {|{"oneOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]}|})
