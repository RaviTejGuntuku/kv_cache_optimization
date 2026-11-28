open Regular_language

exception Unsupported of string

let literal = Canonical_string.literal

let rec expression numeric_profile (plan : Plan.t) =
  match plan.node with
  | Plan.Integer_choices values ->
      Alt (List.map (fun value -> literal (Z.to_string value)) (Plan.Nonempty.to_list values))
  | Plan.Literal_choices values ->
      Alt
        (List.map
           (fun value -> literal (Literal_value.wire value))
           (Plan.Nonempty.to_list values))
  | Plan.Finite values ->
      Alt
        (Plan.Nonempty.to_list values
        |> List.map (fun value ->
            literal
              (match Plan.Scalar.to_json value with
              | `String text -> Json.canonical_string text
              | other -> Json.to_string other)))
  | Plan.Numeric_value numeric ->
      let profile =
        match numeric_profile with
        | Some profile -> profile
        | None ->
            raise
              (Unsupported
                 "Canonical numeric leaves need explicit numeric limits")
      in
      if numeric.integer_wire = Numeric_language.Digits_only then
        Automaton numeric.automaton
      else
        let canonical = Numeric_language.compile_canonical ~profile
            ~integer:numeric.integer numeric.constraints in
        let canonical = fst (Numeric_language.partition canonical numeric) in
        let canonical = match canonical with
          | Some canonical -> canonical
          | None -> raise (Unsupported "Numeric domain has no canonical representation") in
        Automaton canonical.automaton
  | Plan.String_value bounds ->
      Canonical_string.expression ~minimum:bounds.lower ~maximum:bounds.upper
  | Plan.Regular_string regular -> Automaton regular.automaton
  | Plan.Object record ->
      if record.additional <> Plan.Closed then
        raise (Unsupported "Canonical record must be closed");
      if
        List.exists
          (fun (slot : Plan.slot) -> slot.requires <> None)
          record.slots
      then raise (Unsupported "Canonical dependent record fields are pending");
      (* Global name order gives equal objects the same wire even when different
         union branches declare their fields in different source orders. *)
      let slots =
        List.sort
          (fun (a : Plan.slot) b -> String.compare a.name b.name)
          record.slots
      in
      let first, _ =
        List.fold_right
          (fun (slot : Plan.slot) (first, following) ->
            let field =
              Seq
                [
                  literal (Json.canonical_string slot.name);
                  literal ":";
                  expression numeric_profile slot.plan;
                ]
            in
            if slot.required then
              (Seq [ field; following ], Seq [ literal ","; field; following ])
            else
              ( Alt [ first; Seq [ field; following ] ],
                Seq [ Alt [ Epsilon; Seq [ literal ","; field ] ]; following ]
              ))
          slots (Epsilon, Epsilon)
      in
      Seq [ literal "{"; first; literal "}" ]
  | Plan.Union branches ->
      Alt
        (Plan.Nonempty.to_list branches
        |> List.map (fun (branch : Plan.branch) ->
            expression numeric_profile branch.alternative))
  | Plan.Call _ | Plan.Dictionary _ | Plan.Any_json | Plan.Number_value _
  | Plan.Array _ | Plan.Tuple _ | Plan.Unique_array _ | Plan.Distinct_array _
  | Plan.Distinct_matching _ | Plan.Matching_array _ | Plan.Partitioned_array _ | Plan.Dispatch _ | Plan.Object_merge _
  | Plan.Counted_object _ ->
      raise
        (Unsupported "Canonical construction for this item shape is pending")

let compile ~numeric_profile ~max_bytes ~schema plan =
  let automaton, minimum = compile_expr (expression numeric_profile plan) in
  let maximum =
    match maximum_bytes automaton with
    | Some maximum -> min max_bytes maximum
    | None -> max_bytes
  in
  let automaton =
    match maximum_bytes automaton with
    | Some _ -> minimize_acyclic automaton
    | None -> automaton
  in
  let shape =
    match plan.Plan.node with
    | Plan.Numeric_value numeric -> Plan.Numeric numeric.integer
    | Plan.String_value _ | Plan.Regular_string _ -> Plan.Text
    | Plan.Object _ -> Plan.Record
    | _ -> Plan.Other
  in
  {
    Plan.wire_language = automaton;
    wire_minimum = minimum;
    wire_maximum = maximum;
    shape;
    schema_json = Json.to_string schema;
  }
