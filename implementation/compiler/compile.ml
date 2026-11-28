open Diagnostic
(** Command-line boundary; compilation stages do not perform I/O. *)

open Schema_json

let () =
  try
    if Array.length Sys.argv < 3 || Array.length Sys.argv > 5 then
      fail Invalid_request ""
        "Usage: compile SCHEMA MAX_OUTPUT_BYTES [NUMERIC_PROFILE_JSON \
         [GENERATION_LIMITS_JSON]]";
    let budget =
      try int_of_string Sys.argv.(2)
      with _ -> fail Invalid_request "" "Invalid byte budget"
    in
    if budget < 0 || budget > 100000000 then
      fail Invalid_request "" "Byte budget must be 0..100000000";
    let numeric_profile =
      if Array.length Sys.argv >= 4 then
        match Json.from_string Sys.argv.(3) with
        | `Null -> None
        | value -> Some (Numeric_profile.decode value)
      else None
    in
    let max_recursive_calls =
      if Array.length Sys.argv < 5 then 128
      else
        match Json.from_string Sys.argv.(4) with
        | `Assoc [ ("max_recursive_calls", `Int n) ]
          when n >= 0 && n <= 100000000 ->
            n
        | _ ->
            fail Invalid_request ""
              "Expected max_recursive_calls integer in 0..100000000"
    in
    let source_schema = Json.from_file Sys.argv.(1) in
    let schema = Dialect.portable_unversioned source_schema in
    let legacy =
      match schema with
      | `Assoc xs -> (
          match get "$schema" xs with
          | Some (`String uri) ->
              List.mem uri
                [
                  "http://json-schema.org/draft-04/schema#";
                  "http://json-schema.org/draft-06/schema#";
                  "http://json-schema.org/draft-07/schema#";
                ]
          | _ -> false)
      | _ -> false
    in
    let draft4 = Dialect.is_draft4 schema in
    let draft2019 = Dialect.is_draft2019 schema in
    Validate.structure ~legacy:(legacy || draft2019) "#" schema;
    if draft4 then ignore (Dialect.shared_draft4 "#" schema);
    let draft6 = Dialect.is_draft6 schema in
    (* Drafts 6 and 7 share legacy identifier and reference-sibling semantics. *)
    let draft7 = draft6 || Dialect.is_draft7 schema in
    let graph = Resolve.reference_graph ~draft7 ~draft4 ~tuple_items:draft2019 schema in
    if draft4 then Draft4_integer_policy.check graph;
    (match Reference_graph.zero_progress_cycles graph with
    | (path :: _) :: _ ->
        fail Construction_unavailable path
          "Same-instance reference cycle requires zero-progress normalization"
    | _ -> ());
    let recursive =
      List.exists
        (fun (component : Reference_graph.component) -> component.recursive)
        (Reference_graph.components graph)
    in
    let plan =
      if recursive then (
        Composition_policy.check ~tuple_items:draft2019 ~legacy:(draft7 || draft4) graph;
        Recursive_compile.compile ?numeric_profile ~max_output_bytes:budget
          ~max_recursive_calls ~draft2019 ~draft6 ~draft7 ~draft4 graph)
      else
        let resolved = Resolve.local_refs ~draft7 ~draft4 ~tuple_items:draft2019 schema in
        let resolved =
          if draft2019 then Dialect.shared_draft2019 "#" resolved
          else if draft6 then Dialect.shared_draft6 "#" resolved
          else if draft7 then Dialect.shared_draft7 "#" resolved
          else if draft4 then Dialect.shared_draft4 "#" resolved
          else resolved
        in
        Lower.compile ?numeric_profile
          ~integer_wire:
            (if draft4 then Numeric_language.Digits_only
             else Numeric_language.Mathematical)
          ~max_output_bytes:budget "#"
          (Normalize.schema (Schema.decode "#" resolved))
    in
    if Plan.minimum_bytes plan > budget then
      fail No_instance_within_limits "#" "No value fits byte budget";
    let unconstrained_number =
      match numeric_profile with
      | Some profile when Plan.uses_unconstrained_json plan ->
          Plan.make
            (Plan.Numeric_value
               (Numeric_language.compile ~profile ~integer:false
                  Numeric_constraints.empty))
      | _ -> Plan.make (Plan.Number_value Plan.Number)
    in
    let program = Emit.program plan in
    let artifact =
      obj
        [
          ("source_schema", source_schema);
          ("source_dialect_profile",
           if source_schema = schema then `Null
           else `String "portable-common-v2");
          ("format_mode", `String "annotation");
          ("max_recursive_calls", int max_recursive_calls);
          ( "numeric_profile",
            match numeric_profile with
            | None -> `Null
            | Some p -> Numeric_profile.to_json p );
          ("version", `String "value-plan-v34");
          ("cost_model", `String "compact-utf8-json-bytes-v1");
          ("max_output_bytes", int budget);
          ("max_unconstrained_nesting", int 128);
          ("unconstrained_number", Emit.plan unconstrained_number);
          ("procedures", `List program.procedures);
          ("plan", program.entry);
        ]
    in
    print_endline
      (Json.to_string
         (obj
            [ ("status", `String "compiled");
              ("artifact", artifact);
              ("prompt_contract", Prompt_contract.to_json Prompt_contract.current);
              ("sequential_prompt_contract", Prompt_contract.sequential) ]))
  with
  | Failure_code (code, path, message) ->
      print_endline
        (Json.to_string
           (obj
              [
                ("status", `String "error");
                ("code", `String (Diagnostic.code_name code));
                ("path", `String path);
                ("message", `String message);
              ]));
      exit 1
  | Yojson.Json_error message ->
      print_endline
        (Json.to_string
           (obj
              [
                ("status", `String "error");
                ("code", `String "INVALID_SCHEMA");
                ("message", `String message);
              ]));
      exit 1
  | Out_of_memory | Stack_overflow ->
      print_endline
        {|{"status":"error","code":"COMPILE_RESOURCE_EXHAUSTED","message":"Compilation exhausted memory or stack; no satisfiability conclusion"}|};
      exit 1
  | Sys_error message ->
      print_endline
        (Json.to_string
           (obj
              [
                ("status", `String "error");
                ("code", `String "INPUT_ERROR");
                ("message", `String message);
              ]));
      exit 1
  | Json.Util.Type_error (message, _) ->
      print_endline
        (Json.to_string
           (obj
              [
                ("status", `String "error");
                ("code", `String "INVALID_SCHEMA");
                ("message", `String message);
              ]));
      exit 1
