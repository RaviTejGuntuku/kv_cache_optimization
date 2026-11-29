(** Local, language-preserving rewrites. No branch search or witness selection.
*)
let stable_unique values =
  List.fold_left
    (fun acc value -> if List.mem value acc then acc else acc @ [ value ])
    [] values

(* Parent property assertions apply unconditionally. Repeating an identical
   assertion in a choice branch adds no constraint, but can hide a presence-only
   choice from the exact-one-field constructor. No implication search is needed. *)
let redundant_branch_properties (fields : Schema.assertions) =
  let simplify = function
    | Schema.Assertions branch when branch.properties <> []
        && List.for_all (fun key -> List.mem key
             ([ "properties"; "required" ] @ Schema_json.annotations)) branch.keys
        && List.for_all (fun (name, child) ->
             List.assoc_opt name fields.properties = Some child) branch.properties ->
        Schema.Assertions (Schema.without [ "properties" ] { branch with properties = [] })
    | branch -> branch
  in
  { fields with applicators = List.map (fun (kind, branches) ->
        match kind with
        | Schema.Any_of | Schema.One_of -> kind, List.map simplify branches
        | Schema.All_of -> kind, branches) fields.applicators }

(* Constant matching predicates are just array-length constraints. Apply this
   only after selecting the array type, so other JSON types remain feasible. *)
let constant_contains (fields : Schema.assertions) =
  let constant = function
    | Schema.True -> Some true
    | Schema.False -> Some false
    | Schema.Assertions predicate
      when List.for_all
             (fun key -> List.mem key Schema_json.annotations)
             predicate.keys ->
        Some true
    | _ -> None
  in
  match (fields.types, Option.bind fields.contains constant) with
  | Some (Schema.Single Schema.Array), Some matches
    when fields.unevaluated_items = None ->
      let minimum = Option.value fields.min_contains ~default:1
      and maximum = Option.value fields.max_contains ~default:max_int in
      let lower = Option.value fields.min_items ~default:0
      and upper = Option.value fields.max_items ~default:max_int in
      let lower, upper =
        if matches then (max lower minimum, min upper maximum)
        else (lower, upper)
      in
      if minimum > maximum || lower > upper || ((not matches) && minimum > 0)
      then Schema.False
      else
        let reduced =
          Schema.without
            [ "contains"; "minContains"; "maxContains" ]
            {
              fields with
              contains = None;
              min_contains = None;
              max_contains = None;
              min_items = Some lower;
              max_items = (if upper = max_int then None else Some upper);
            }
        in
        Schema.Assertions
          (Schema.with_keys
             ("minItems" :: (if upper = max_int then [] else [ "maxItems" ]))
             reduced)
  | _ -> Schema.Assertions fields

(* Only local evaluated locations are known here. In-place applicators can
   contribute annotations, even when their assertion result looks redundant.
   Leave those scopes intact for lowering to reject, rather than flatten them. *)
let local_closure (fields : Schema.assertions) =
  let local =
    not
      (List.exists
         (fun key -> Schema.has key fields)
         [ "$ref"; "allOf"; "anyOf"; "oneOf"; "if"; "then"; "else";
           "dependentSchemas"; "dependencies" ])
  in
  let fields =
    match fields.unevaluated_properties with
    | Some closure when local ->
        Schema.with_keys [ "additionalProperties" ]
          (Schema.without [ "unevaluatedProperties" ]
             { fields with
               additional_properties =
                 Some (Option.value fields.additional_properties ~default:closure);
               unevaluated_properties = None })
    | _ -> fields
  in
  match fields.unevaluated_items with
  | Some closure when local && fields.contains = None ->
      Schema.with_keys [ "items" ]
        (Schema.without [ "unevaluatedItems" ]
           { fields with
             items = Some (Option.value fields.items ~default:closure);
             unevaluated_items = None })
  | _ -> fields

(* Compute annotations from the original scopes, before intersection inserts
   defaults or erases conjunct boundaries. Then express closure as a separate
   assertion, preserving every conjunct's own additional-property rule. *)
let conjunctive_object_closure (source : Schema.assertions) (fields : Schema.assertions) =
  match fields.unevaluated_properties with
  | Some closure when Schema.has "allOf" source ->
      let evaluated = Static_evaluation.object_keys
          (Schema.Assertions { source with unevaluated_properties = None }) in
      let base = Schema.without [ "unevaluatedProperties" ]
          { fields with unevaluated_properties = None } in
      (match evaluated with
       | Static_evaluation.Unknown_keys -> fields
       | Static_evaluation.All_keys -> base
       | Static_evaluation.Named_keys names ->
           let closing = Schema.Assertions
               { Schema.empty with keys = [ "properties"; "additionalProperties" ];
                 properties = List.map (fun name -> name, Schema.True) names;
                 additional_properties = Some closure } in
           let branches = List.concat_map (function
               | Schema.All_of, branches -> branches
               | _ -> assert false) base.applicators in
           Schema.with_keys [ "allOf" ]
             { base with applicators = [ Schema.All_of, branches @ [ closing ] ] })
  | _ -> fields

let static_array_closure (source : Schema.assertions) (fields : Schema.assertions) =
  match fields.unevaluated_items with
  | Some closure when Schema.has "allOf" source || Option.is_some source.contains ->
      let evaluated = Static_evaluation.array_items
          (Schema.Assertions { source with unevaluated_items = None }) in
      let base = Schema.without [ "unevaluatedItems" ]
          { fields with unevaluated_items = None } in
      (match evaluated with
       | Static_evaluation.Unknown_items -> fields
       | Static_evaluation.All_items -> base
       | Static_evaluation.Prefix_items length ->
           let closing = Schema.Assertions
               { Schema.empty with keys = "items" :: (if length = 0 then [] else [ "prefixItems" ]);
                 prefix_items = List.init length (fun _ -> Schema.True);
                 items = Some closure } in
           let branches = List.concat_map (function
               | Schema.All_of, branches -> branches
               | _ -> assert false) base.applicators in
           Schema.with_keys [ "allOf" ]
             { base with applicators = [ Schema.All_of, branches @ [ closing ] ] })
  | _ -> fields

(* A single conditional block under allOf has the same object scope as its
   parent. Independent root and allOf blocks can be passed to the partitioner
   without constructing their Cartesian product. *)
let conditional_blocks (fields : Schema.assertions) =
  let conditional = function
    | Schema.Assertions child -> child.condition <> None && List.for_all
        (fun key -> List.mem key ([ "if"; "then"; "else" ] @ Schema_json.annotations)) child.keys
    | _ -> false in
  match fields.applicators with
  | [ Schema.All_of, branches ] when branches <> [] && List.for_all conditional branches ->
      (match fields.condition, branches with
       | None, [ Schema.Assertions branch ] ->
           Schema.with_keys [ "if"; "then"; "else" ]
             (Schema.without [ "allOf" ]
                { fields with applicators = []; condition = branch.condition;
                  consequent = branch.consequent; alternative = branch.alternative })
       | Some guard, _ ->
           let branch = Schema.Assertions { Schema.empty with
               keys = [ "if"; "then"; "else" ]; condition = Some guard;
               consequent = fields.consequent; alternative = fields.alternative } in
           Schema.without [ "if"; "then"; "else" ]
             { fields with condition = None; consequent = None; alternative = None;
               applicators = [ Schema.All_of, branch :: branches ] }
       | _ -> fields)
  | _ -> fields

let unconstrained = function
  | Schema.True -> true
  | Schema.Assertions fields ->
      List.for_all (fun key -> List.mem key Schema_json.annotations) fields.keys
  | _ -> false

(* Erase a conditional only when both outcomes add no assertion and every
   evaluated property it can contribute is already evaluated unconditionally.
   This retains unevaluatedProperties semantics, including enclosing scopes.
   Nested predicates need not be solved: their truth cannot affect validity. *)
let vacuous_object_conditional (fields : Schema.assertions) =
  let declared name = List.mem_assoc name fields.properties in
  let local keys child = List.for_all
      (fun key -> List.mem key (keys @ Schema_json.annotations)) child.Schema.keys in
  let consequence = function
    | None | Some Schema.True -> true
    | Some (Schema.Assertions child) ->
        local [ "properties" ] child
        && List.for_all (fun (name, value) -> declared name && unconstrained value)
             child.properties
    | _ -> false in
  let neutral_guard = function
    | Some (Schema.True | Schema.False) -> true
    | Some (Schema.Assertions guard) ->
        local [ "type"; "properties"; "required" ] guard
        && List.for_all (fun (name, _) -> declared name) guard.properties
    | _ -> false in
  if fields.types = Some (Schema.Single Schema.Object)
     && neutral_guard fields.condition
     && consequence fields.consequent && consequence fields.alternative then
    Schema.without [ "if"; "then"; "else" ]
      { fields with condition = None; consequent = None; alternative = None }
  else fields

let rec schema = function
  | Schema.Reference _ as reference -> reference
  | Schema.True -> Schema.True
  | Schema.False -> Schema.False
  | Schema.Assertions fields
    when (match fields.negated with Some child -> unconstrained child | None -> false) ->
      Schema.False
  | Schema.Assertions fields -> (
      let types =
        match fields.types with
        | Some (Schema.Union [ typ ]) -> Some (Schema.Single typ)
        | Some (Schema.Union types) when List.mem Schema.Number types ->
            Some (Schema.Union (List.filter (( <> ) Schema.Integer) types))
        | other -> other
      in
      let fields =
        match types with
        | Some (Schema.Single (Schema.Number | Schema.Integer))
        | Some (Schema.Union _)
        | None ->
            fields
        | Some (Schema.Single _) ->
            Schema.without
              [
                "minimum";
                "maximum";
                "exclusiveMinimum";
                "exclusiveMaximum";
                "multipleOf";
              ]
              { fields with numeric = Numeric_constraints.empty }
      in
      let fields =
        match types with
        | Some (Schema.Single Schema.Array) | Some (Schema.Union _) | None ->
            fields
        | Some (Schema.Single _) ->
            Schema.without
              [
                "items";
                "prefixItems";
                "minItems";
                "maxItems";
                "uniqueItems";
                "contains";
                "minContains";
                "maxContains";
                "unevaluatedItems";
              ]
              {
                fields with
                items = None;
                prefix_items = [];
                min_items = None;
                max_items = None;
                unique_items = false;
                contains = None;
                unevaluated_items = None;
                min_contains = None;
                max_contains = None;
              }
      in
      let fields =
        match types with
        | Some (Schema.Single Schema.String) | Some (Schema.Union _) | None ->
            fields
        | Some (Schema.Single _) ->
            Schema.without
              [ "minLength"; "maxLength"; "pattern" ]
              {
                fields with
                min_length = None;
                max_length = None;
                pattern = None;
              }
      in
      let fields =
        match types with
        | Some (Schema.Single Schema.Object) | Some (Schema.Union _) | None ->
            fields
        | Some (Schema.Single _) ->
            Schema.without
              [
                "properties";
                "patternProperties";
                "required";
                "additionalProperties";
                "unevaluatedProperties";
                "propertyNames";
                "minProperties";
                "maxProperties";
                "dependentRequired";
              ]
              {
                fields with
                properties = [];
                pattern_properties = [];
                required = [];
                additional_properties = None;
                unevaluated_properties = None;
                property_names = None;
                min_properties = None;
                max_properties = None;
                dependent_required = None;
              }
      in
      let normalized =
        {
          fields with
          types;
          enum = Option.map stable_unique fields.enum;
          properties =
            List.map
              (fun (name, value) -> (name, schema value))
              fields.properties;
          pattern_properties =
            List.map
              (fun (name, value) -> (name, schema value))
              fields.pattern_properties;
          property_names = Option.map schema fields.property_names;
          items = Option.map schema fields.items;
          prefix_items = List.map schema fields.prefix_items;
          contains = Option.map schema fields.contains;
          unevaluated_items = Option.map schema fields.unevaluated_items;
          unevaluated_properties = Option.map schema fields.unevaluated_properties;
          additional_properties = Option.map schema fields.additional_properties;
          applicators =
            List.map
              (fun (kind, branches) -> (kind, List.map schema branches))
              fields.applicators;
          negated = Option.map schema fields.negated;
          condition = Option.map schema fields.condition;
          consequent = Option.map schema fields.consequent;
          alternative = Option.map schema fields.alternative;
        }
      in
      let normalized = redundant_branch_properties normalized |> conditional_blocks
          |> vacuous_object_conditional in
      let normalized = conjunctive_object_closure fields normalized
          |> static_array_closure fields |> local_closure in
      match Finite_conditional_groups.specialize normalized with
      | Some reduced -> schema reduced
      | None when Option.is_some (Presence_formula.partition normalized) ->
          (* Preserve the finite controller and one presence bit for their exact
             two-state specialization instead of distributing common siblings. *)
          constant_contains normalized
      | None ->
          match Intersection.conjunction normalized with
          | None -> constant_contains normalized
          | Some reduced -> schema reduced)
