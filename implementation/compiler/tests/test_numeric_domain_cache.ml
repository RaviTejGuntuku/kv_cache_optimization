let profile digits = Numeric_profile.decode
    (`Assoc [ "significant_digits", `Int digits; "min_order", `Int (-1);
              "max_order", `Int 1 ])
let schema text = Schema.decode "#" (Json.from_string text)
let compile ?profile ?wire cache text =
  Lower.compile ?numeric_profile:profile ?integer_wire:wire ~numeric_domains:cache
    ~max_output_bytes:8192 "#" (schema text)
let domain plan = match plan.Plan.node with
  | Plan.Numeric_value domain -> domain
  | _ -> failwith "Expected numeric constructor"
let accepts domain wire =
  let state = ref 0 in
  String.iter (fun c -> if !state >= 0 then
      state := domain.Numeric_language.automaton.transitions.(!state).(Char.code c)) wire;
  !state >= 0 && domain.automaton.accepting.(!state)
let () =
  let cache = Lower.create_numeric_domain_cache () in
  let number = {|{"type":"number"}|} in
  let small = compile ~profile:(profile 1) cache number in
  let repeated = compile ~profile:(profile 1) cache number in
  assert (domain small == domain repeated);
  let fresh = compile ~profile:(profile 1) (Lower.create_numeric_domain_cache ()) number in
  assert (Emit.plan small = Emit.plan fresh);
  let larger = compile ~profile:(profile 2) cache number in
  assert (not (accepts (domain small) "1.2"));
  assert (accepts (domain larger) "1.2");
  let integer = compile ~profile:(profile 2) cache {|{"type":"integer"}|} in
  assert (not (accepts (domain integer) "1.2"));
  assert (accepts (domain integer) "1e1");
  let digits = compile ~profile:(profile 2) ~wire:Numeric_language.Digits_only
      cache {|{"type":"integer"}|} in
  assert (not (accepts (domain digits) "1e1"));
  let constrained = compile ~profile:(profile 2) cache
      {|{"type":"number","minimum":2}|} in
  assert (not (accepts (domain constrained) "1.2"));
  (* The profile-free finite-controller check must never see a cached,
     profile-truncated domain. This also tests absence of a profile in the key. *)
  let bounded = {|{"type":"number","minimum":0}|} in
  let limited = compile ~profile:(profile 1) cache bounded in
  let unlimited = compile cache bounded in
  assert (not (accepts (domain limited) "1.2"));
  assert (accepts (domain unlimited) "1.2")
