let field name value = List.assoc name (Schema_json.fields "#" value)
let repeated count child = Plan.make (Plan.Tuple
    { prefix = List.init count (fun _ -> Plan.make child); tail = None;
      length_minimum = count; length_maximum = count })
let check_calls program =
  let rec walk limit = function
    | `Assoc fields ->
        (match List.assoc_opt "op" fields with
         | Some (`String "call") ->
             let id = match List.assoc "procedure" fields with `Int n -> n | _ -> assert false in
             assert (id >= 0 && id < limit)
         | _ -> ());
        List.iter (fun (_, value) -> walk limit value) fields
    | `List values -> List.iter (walk limit) values
    | _ -> () in
  List.iteri (fun index body -> walk index body) program.Emit.procedures;
  walk (List.length program.procedures) program.entry
let () =
  let domain = Regular_language.compile "^[ab]+$" 1 (Some 8) in
  let root = repeated 100 (Plan.Regular_string domain) in
  let program = Emit.program root in
  assert (List.length program.procedures = 1);
  let prefix = Json.Util.to_list (field "prefix" program.entry) in
  assert (field "op" (List.hd prefix) = `String "string_dfa");
  List.iter (fun item -> assert (field "op" item = `String "call")) (List.tl prefix);
  assert (String.length (Json.to_string program.entry)
          < String.length (Json.to_string (Emit.plan root)) / 4);
  check_calls program;
  let linked = Plan.make (Plan.Tuple
      { prefix = [ Plan.make (Plan.Call root); Plan.make (Plan.Call root) ];
        tail = None; length_minimum = 2; length_maximum = 2 }) in
  check_calls (Emit.program linked);
  (* Independently prepared records stay separate, even with equal contents. *)
  let other = Regular_language.compile "^[ab]+$" 1 (Some 8) in
  let separate = Plan.make (Plan.Tuple
      { prefix = [ Plan.make (Plan.Regular_string domain);
                   Plan.make (Plan.Regular_string other) ];
        tail = None; length_minimum = 2; length_maximum = 2 }) in
  assert ((Emit.program separate).procedures = []);
  let profile = Numeric_profile.decode (Json.from_string
      {|{"significant_digits":2,"min_order":-1,"max_order":1}|}) in
  let number = Numeric_language.compile ~profile ~integer:false Numeric_constraints.empty in
  let numbers = Emit.program (repeated 50 (Plan.Numeric_value number)) in
  assert (List.length numbers.procedures = 1);
  assert (field "op" (List.hd numbers.procedures) = `String "number_dfa");
  check_calls numbers
