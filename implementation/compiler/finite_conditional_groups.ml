(* A group tests one explicit finite scalar controller. Specialize once per
   value, not once per combination of guards. Every residual remains a complete
   schema; unavailable intersections leave the original group untouched. *)
exception Not_local

let allowed keys fields =
  List.for_all (fun key -> List.mem key (keys @ Schema_json.annotations))
    fields.Schema.keys

let merge left right =
  match Intersection.deterministic left right with
  | Some result -> result
  | None -> raise Not_local

let accepts schema value =
  try ignore (Finite_literal.compile "#" schema [ value ]); true with
  | Diagnostic.Failure_code (Diagnostic.Unsatisfiable_schema, _, _) -> false

let specialize (parent : Schema.assertions) =
  try
    let branches = match parent.applicators with
      | [ Schema.All_of, branches ] -> branches
      | _ -> raise Not_local in
    if parent.condition <> None then raise Not_local;
    let conditional = function
      | Schema.Assertions fields when fields.condition <> None -> true
      | _ -> false in
    let conditions, bases = List.partition conditional branches in
    if List.length conditions < 2 then raise Not_local;
    let base = Schema.Assertions
        (Schema.without [ "allOf" ] { parent with applicators = [] }) in
    let base = match List.fold_left merge base bases with
      | Schema.Assertions base when base.types = Some (Schema.Single Schema.Object)
          && base.dependent_required = None -> base
      | _ -> raise Not_local in
    let parse = function
      | Schema.Assertions fields when allowed [ "if"; "then"; "else" ] fields ->
          let guard = match fields.condition with
            | Some (Schema.Assertions guard)
                when allowed [ "type"; "properties"; "required" ] guard
                  && (guard.types = None || guard.types = Some (Schema.Single Schema.Object)) -> guard
            | _ -> raise Not_local in
          let name, predicate = match guard.properties, guard.required with
            | [ pair ], _ -> pair
            | [], [ name ] -> name, Schema.True
            | _ -> raise Not_local in
          if List.exists ((<>) name) guard.required then raise Not_local;
          let rec local_predicate = function
            | Schema.True | Schema.False -> ()
            | Schema.Assertions fields when allowed
                [ "type"; "const"; "enum"; "minimum"; "maximum";
                  "exclusiveMinimum"; "exclusiveMaximum"; "multipleOf";
                  "minLength"; "maxLength"; "pattern"; "not" ] fields ->
                Option.iter local_predicate fields.negated
            | _ -> raise Not_local in
          local_predicate predicate;
          name, guard, predicate, fields
      | _ -> raise Not_local in
    let groups = List.map parse conditions in
    let controller, _, _, _ = List.hd groups in
    if List.exists (fun (name, _, _, _) -> name <> controller) groups then raise Not_local;
    let domain = match List.assoc_opt controller base.properties with
      | Some (Schema.Assertions fields as domain) ->
          let values = match Finite_literal.candidates fields, fields.types with
            | Some values, _ -> values
            | None, Some (Schema.Single Schema.Boolean) -> [ `Bool false; `Bool true ]
            | _ -> raise Not_local in
          List.filter (fun raw ->
              let value = Literal_value.of_json "#" raw in
              (match value with Literal_value.Array _ | Literal_value.Object _ -> raise Not_local | _ -> ());
              accepts domain raw) values
          |> List.sort_uniq compare
      | _ -> raise Not_local in
    let consequence = function
      | None -> Schema.True, []
      | Some (Schema.True | Schema.False as schema) -> schema, []
      | Some (Schema.Assertions fields) ->
          let fields = match fields.negated with
            | None -> fields
            | Some (Schema.Assertions excluded) when allowed [ "required" ] excluded ->
                (match excluded.required with
                 | [ name ] ->
                     (* On the known object domain, not(required [name]) is
                        precisely properties[name] = false. False intersects
                        any existing value assertion; preserve required so a
                        contradictory consequence stays impossible. *)
                     Schema.with_keys [ "properties" ]
                       (Schema.without [ "not" ] { fields with negated = None;
                         properties = (name, Schema.False) ::
                           List.remove_assoc name fields.properties })
                 | _ -> raise Not_local)
            | _ -> raise Not_local in
          if not (allowed [ "type"; "properties"; "required" ] fields)
             || List.mem_assoc controller fields.properties || List.mem controller fields.required
          then raise Not_local;
          Schema.Assertions fields,
          List.sort_uniq String.compare (fields.required @ List.map fst fields.properties)
      | _ -> raise Not_local in
    (* Check both outcomes, even if one is unreachable: policy rejection is not
       weakened merely because a convenient controller happens to prune it. *)
    let groups = List.map (fun (_, guard, predicate, (fields : Schema.assertions)) ->
        guard, predicate, consequence fields.consequent, consequence fields.alternative) groups in
    let choices = (if List.mem controller base.required then [] else [ None ])
                  @ List.map Option.some domain in
    let residual choice =
      let selected = List.map (fun (guard, predicate, yes, no) ->
          let matches = match choice with
            | None -> not (List.mem controller guard.Schema.required)
            | Some raw -> accepts predicate raw in
          if matches then yes else no) groups in
      let targets = List.concat_map snd selected in
      if List.length targets <> List.length (List.sort_uniq String.compare targets)
      then raise Not_local;
      let properties = List.map (fun (name, schema) -> name,
          if name <> controller then schema else
            match choice with None -> Schema.False | Some raw -> Schema.literal raw) base.properties in
      let required = match choice with None -> base.required
        | Some _ -> List.sort_uniq String.compare (controller :: base.required) in
      (* Source metadata is independently consumed by the model/selector.
         Carry the same controller lock as the typed residual, including the
         optional-absent case; retaining base.source alone describes every
         original controller value instead of this particular alternative. *)
      let controller_rule = match choice with
        | None -> `Bool false
        | Some raw -> `Assoc [ "const", raw ] in
      let lock = `Assoc
          ([ "type", `String "object";
             "properties", `Assoc [ controller, controller_rule ] ]
           @ match choice with None -> []
             | Some _ -> [ "required", `List [ `String controller ] ]) in
      let source = `Assoc [ "allOf", `List [ base.source; lock ] ] in
      let fixed = Schema.Assertions (Schema.with_keys [ "properties"; "required" ]
          { base with properties; required; source }) in
      List.fold_left (fun schema (consequence, _) -> merge schema consequence) fixed selected in
    let alternatives = List.map residual choices in
    Some (match alternatives with
      | [] -> Schema.False
      | alternatives -> Schema.Assertions { Schema.empty with
          keys = [ "anyOf" ]; applicators = [ Schema.Any_of, alternatives ];
          source = parent.source })
  with Not_local -> None
