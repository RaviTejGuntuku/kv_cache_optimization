let compile cache ?(path="#") pattern minimum maximum =
  let schema = Schema.decode path (`Assoc
      [ "type", `String "string"; "pattern", `String pattern;
        "minLength", `Int minimum; "maxLength", `Int maximum ]) in
  Lower.compile ~string_domains:cache ~max_output_bytes:8192 path schema
let domain plan = match plan.Plan.node with
  | Plan.Regular_string domain -> domain
  | _ -> failwith "Expected regular string constructor"
let () =
  let cache = Lower.create_string_domain_cache () in
  let original = compile cache "^[ab]*$" 0 3 in
  let repeated = compile cache "^[ab]*$" 0 3 in
  assert (domain original == domain repeated);
  let fresh = compile (Lower.create_string_domain_cache ()) "^[ab]*$" 0 3 in
  assert (Emit.plan original = Emit.plan fresh);
  assert (Regular_language.accepts_plan (domain original) "");
  let positive = compile cache "^[ab]*$" 1 3 in
  assert (not (Regular_language.accepts_plan (domain positive) ""));
  let shorter = compile cache "^[ab]*$" 0 1 in
  assert (not (Regular_language.accepts_plan (domain shorter) "ab"));
  let different = compile cache "^a*$" 0 3 in
  assert (not (Regular_language.accepts_plan (domain different) "b"));
  (* Products must not mutate the prepared base used by another consumer. *)
  let excluded = Regular_language.exclude_strings (domain original) [ "a" ] in
  assert (not (Regular_language.accepts_plan excluded "a"));
  let matching, _ = Regular_language.partition (domain original) (domain different).automaton in
  assert (not (Regular_language.accepts_plan (Option.get matching) "b"));
  assert (Regular_language.accepts_plan (domain repeated) "a");
  assert (Regular_language.accepts_plan (domain repeated) "b");
  assert (Emit.plan original = Emit.plan fresh);
  List.iter (fun path ->
      try ignore (compile cache ~path "(" 0 3); assert false
      with Diagnostic.Failure_code (Diagnostic.Invalid_schema, at, _) ->
        assert (at = path ^ "/pattern")) [ "#/first"; "#/second" ]
