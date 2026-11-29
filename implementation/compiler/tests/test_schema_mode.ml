let lower text =
  Lower.compile ~max_output_bytes:max_int ~default_max_items:16
    ~default_max_value_bytes:256 ~default_max_properties:16 ~default_max_key_bytes:128
    "#" (Normalize.schema (Schema.decode "#" (Json.from_string text)))

let () =
  Diagnostic.schema_preserving := true;
  Fun.protect ~finally:(fun () -> Diagnostic.schema_preserving := false) (fun () ->
      (match (lower {|{"type":"array","items":{"const":0},"minItems":17}|}).node with
       | Plan.Array a -> assert (a.item_count.lower = 17 && a.item_count.upper = Some 17)
       | _ -> assert false);
      (match (lower {|{"type":"array","items":{"const":0},"minItems":17,"maxItems":30}|}).node with
       | Plan.Array a -> assert (a.item_count.upper = Some 30)
       | _ -> assert false);
      assert ((lower {|{"type":"string","minLength":100000001}|}).min_bytes = 100000003);
      assert ((lower {|{"type":"array","items":{"const":0},"minItems":100000001}|}).min_bytes = 200000003);
      (* An operationally unrepresentable optional field must never disappear. *)
      (try
         ignore (lower {|{"type":"object","properties":{"x":{"type":"array","minItems":4000000000,"items":{"type":"array","minItems":4000000000,"items":{"const":0}}}},"additionalProperties":false}|});
         assert false
       with Diagnostic.Failure_code (Diagnostic.Resource_profile_unavailable, _, _) -> ());
      (match (lower {|{"type":"object","patternProperties":{"^a*$":{"const":0}},"additionalProperties":false,"minProperties":1,"maxProperties":2}|}).node with
       | Plan.Dictionary { property_counts = Some c; _ } ->
           assert (c.maximum_keys = 2);
           assert (Array.length (List.hd c.capacities).by_length >= 129)
       | _ -> assert false);
      (match (lower {|{"type":"object","patternProperties":{"^a{200}$":{"const":0}},"additionalProperties":false,"minProperties":1,"maxProperties":1}|}).node with
       | Plan.Dictionary { property_counts = Some c; _ } ->
           assert (Array.length (List.hd c.capacities).by_length >= 203)
       | _ -> assert false);
      (match (lower {|{"type":"array","items":{"type":"string","pattern":"^a{300}a*$"},"uniqueItems":true,"minItems":2}|}).node with
       | Plan.Distinct_array a -> assert (a.item.wire_maximum >= 303)
       | _ -> assert false))
