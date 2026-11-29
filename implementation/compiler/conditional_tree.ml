open Diagnostic

type test = Constant of bool | Predicate of { schema : Schema.t; absent_matches : bool }
type t = Leaf of Schema.t option | Branch of {
  test : test; common : Schema.t option; yes : t; no : t;
}

let prepare ~controller ~path ~check_predicate ~leaf schema =
  let guard = function
    | Schema.True -> Constant true
    | Schema.False -> Constant false
    | Schema.Reference _ ->
        fail Construction_unavailable path "Recursive conditional guard pending"
    | Schema.Assertions fields ->
        if List.exists (fun key -> not (List.mem key
            ([ "properties"; "required"; "type" ] @ Schema_json.annotations))) fields.keys
           || (fields.types <> None && fields.types <> Some (Schema.Single Schema.Object))
        then fail Unsupported_combination path "Nested conditional guard must be local to its controller";
        let name, predicate = match fields.properties, fields.required with
          | [ pair ], _ -> pair
          | [], [ name ] -> name, Schema.True
          | _ -> fail Unsupported_combination path "Nested conditional must inspect the same controller" in
        if name <> controller || List.exists ((<>) controller) fields.required then
          fail Unsupported_combination path "Nested conditional must inspect the same controller";
        check_predicate predicate;
        Predicate { schema = predicate; absent_matches = not (List.mem controller fields.required) }
  in
  let rec build = function
    | Some (Schema.Assertions fields) when Option.is_some fields.condition ->
        let test = guard (Option.get fields.condition) in
        let common = Schema.without [ "if"; "then"; "else" ]
            { fields with condition = None; consequent = None; alternative = None } in
        (* Validate common assertions and every arm even if some controller
           values cannot reach an arm. Unsupported interaction is structural. *)
        let common = leaf (Some (Schema.Assertions common)) in
        let yes = build fields.consequent and no = build fields.alternative in
        Branch { test; common; yes; no }
    | schema -> Leaf (leaf schema)
  in
  build schema

let select ~path ~matches choice tree =
  let rec visit = function
    | Leaf schema -> schema
    | Branch { test; common; yes; no } ->
        let matched = match test, choice with
          | Constant value, _ -> value
          | Predicate { absent_matches; _ }, None -> absent_matches
          | Predicate { schema; _ }, Some value -> matches schema value in
        match common, visit (if matched then yes else no) with
        | None, _ | _, None -> None
        | Some common, Some selected ->
            (match Intersection.deterministic common selected with
             | Some Schema.False -> None
             | Some schema -> Some schema
             | None -> fail Construction_unavailable path
                 "Nested conditional consequence intersection constructor pending")
  in
  visit tree
