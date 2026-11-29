(* Exact local specialization and sufficient disjointness proofs. No SAT search. *)
let inherit_requirements (parent : Schema.assertions) branch =
  let parent_schema =
    `Assoc
      [
        ("type", `String "object");
        ("required", `List (List.map (fun key -> `String key) parent.required));
      ]
  in
  let fields =
    match branch with
    | Schema.Reference _ ->
        Diagnostic.fail Diagnostic.Construction_unavailable "#"
          "Reference-specialized object alternatives pending"
    | Schema.False -> None
    | Schema.True -> Some Schema.empty
    | Schema.Assertions fields -> Some fields
  in
  match fields with
  | None -> Schema.False
  | Some fields ->
      let admits_object =
        match fields.types with
        | None -> true
        | Some (Schema.Single typ) -> typ = Schema.Object
        | Some (Schema.Union types) -> List.mem Schema.Object types
      in
      if not admits_object then Schema.False
      else
        Schema.Assertions
          (Schema.with_keys [ "type"; "required" ]
             {
               fields with
               types = Some (Schema.Single Schema.Object);
               required =
                 List.sort_uniq String.compare (parent.required @ fields.required);
               source =
                 `Assoc [ ("allOf", `List [ parent_schema; Schema.source branch ]) ];
             })

let finite_tag fields key =
  if not (List.mem key fields.Schema.required) then None
  else
    match List.assoc_opt key fields.properties with
    | Some (Schema.Assertions child) ->
        let candidates =
          match child.enum with
          | Some _ as values -> values
          | None -> Option.map (fun value -> [ value ]) child.const
        in
        Option.bind candidates (fun candidates ->
          try Some (Finite_literal.compile "#" (Schema.Assertions child) candidates)
          with
          | Diagnostic.Failure_code (Diagnostic.Unsatisfiable_schema, _, _) -> Some []
          | Diagnostic.Failure_code _ -> None)
    | _ -> None

let requires_forbidden_key (left : Schema.assertions) (right : Schema.assertions) =
  right.additional_properties = Some Schema.False
  && right.pattern_properties = []
  && List.exists
       (fun key ->
         match List.assoc_opt key right.properties with
         | None | Some Schema.False -> true
         | _ -> false)
       left.required

let disjoint_string_tags (left : Schema.assertions) (right : Schema.assertions) key =
  if not (List.mem key right.required) then false
  else
    match (List.assoc_opt key left.properties, List.assoc_opt key right.properties) with
    | Some (Schema.Assertions a), Some (Schema.Assertions b)
      when a.types = Some (Schema.Single Schema.String)
           && b.types = Some (Schema.Single Schema.String) -> (
        match (a.pattern, b.pattern) with
        | Some x, Some y -> (
            try
              let x = Regular_language.compile x (Option.value a.min_length ~default:0) a.max_length
              and y = Regular_language.compile y (Option.value b.min_length ~default:0) b.max_length in
              not (Regular_language.intersects x.automaton y.automaton)
            with Regular_language.Empty | Regular_language.Invalid _ | Regular_language.Unsupported _ -> false)
        | _ -> false)
    | _ -> false

let disjoint a b =
  match (a, b) with
  | Schema.Assertions left, Schema.Assertions right -> (
      match (left.types, right.types) with
      | Some (Schema.Single Schema.Object), Some (Schema.Single Schema.Object) ->
          requires_forbidden_key left right
          || requires_forbidden_key right left
          || List.exists
            (fun key ->
              match (finite_tag left key, finite_tag right key) with
              | Some xs, Some ys ->
                  not
                    (List.exists
                       (fun x -> List.exists (Literal_value.equal x) ys)
                       xs)
              | _ -> disjoint_string_tags left right key)
            left.required
      | Some (Schema.Single x), Some (Schema.Single y) ->
          x <> y
          && not
               (List.mem x [ Schema.Number; Schema.Integer ]
               && List.mem y [ Schema.Number; Schema.Integer ])
      | _ -> false)
  | _ -> false
