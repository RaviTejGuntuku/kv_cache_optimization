let leaf = Plan.make (Plan.String_value { lower = 0; upper = Some 4 })
let shared body = Plan.make (Plan.Call body)

let pair child =
  Plan.make
    (Plan.Tuple
       {
         prefix = [ shared child; shared child ];
         tail = None;
         length_minimum = 0;
         length_maximum = 2;
       })

let field name value = List.assoc name (Schema_json.fields "#" value)

let () =
  let body = pair leaf in
  let root = pair body in
  let program = Emit.program root in
  assert (List.length program.procedures = 2);
  assert (field "op" (List.hd program.procedures) = `String "string");
  let prefixes = Json.Util.to_list (field "prefix" program.entry) in
  List.iter (fun value -> assert (field "procedure" value = `Int 1)) prefixes;
  assert (Plan.minimum_bytes (shared leaf) = Plan.minimum_bytes leaf);
  assert (not (Plan.uses_unconstrained_json root));
  assert (Plan.uses_unconstrained_json (shared (Plan.make Plan.Any_json)));
  (* Thirty layers represent 2^30 potential paths. Neither serialization nor
     metadata inspection may expand those paths. *)
  let large =
    List.fold_left (fun child _ -> pair child) leaf (List.init 30 Fun.id)
  in
  let encoded = Emit.program large in
  assert (List.length encoded.procedures = 30);
  assert (not (Plan.uses_unconstrained_json large));
  assert (String.length (Json.to_string (`List encoded.procedures)) < 10000)
