(* Exact deterministic intersections. Unsupported combinations remain explicit
   allOf nodes for lowering to reject; they are never weakened. *)
exception Not_mergeable

let combine f a b =
  match (a, b) with
  | None, value | value, None -> value
  | Some a, Some b -> Some (f a b)

let same a b = if a = b then a else raise Not_mergeable
let union a b = List.sort_uniq String.compare (a @ b)

let type_members = function Schema.Single t -> [ t ] | Schema.Union ts -> ts

let intersect_types a b =
  combine
    (fun a b ->
      let common =
        List.concat_map
          (fun a ->
            List.filter_map
              (fun b ->
                if a = b then Some a
                else if List.mem a [ Schema.Number; Schema.Integer ]
                        && List.mem b [ Schema.Number; Schema.Integer ] then
                  Some Schema.Integer
                else None)
              (type_members b))
          (type_members a)
        |> List.sort_uniq compare
      in
      match common with
      | [ typ ] -> Schema.Single typ
      | types -> Schema.Union types)
    a b

let allowed =
  [ "$schema"; "type"; "minimum"; "maximum"; "exclusiveMinimum";
    "exclusiveMaximum"; "multipleOf"; "minLength"; "maxLength"; "pattern";
    "properties"; "required"; "additionalProperties"; "propertyNames";
    "minProperties"; "maxProperties"; "items"; "prefixItems"; "minItems";
    "maxItems"; "uniqueItems"; "contains"; "minContains"; "maxContains" ]
  @ Schema_json.annotations

let supported fields =
  List.for_all (fun key -> List.mem key allowed) fields.Schema.keys
  && (match fields.dialect with
      | None | Some "https://json-schema.org/draft/2020-12/schema"
      | Some "https://json-schema.org/draft/2020-12/schema#" -> true
      | _ -> false)

let source a b =
  `Assoc [ ("allOf", `List [ Schema.source a; Schema.source b ]) ]

(* Keep regular conjunctions as typed AST nodes: their exact intersection is
   constructed once, as a DFA product, during lowering. No regex rewriting or
   normalization fixed point is needed. Untyped string assertions also apply
   vacuously to nonstrings, so this constructor requires an explicit string
   type somewhere in the conjunction. *)
let rec regular_parts = function
  | Schema.True -> Some []
  | Schema.Assertions fields ->
      let local = Schema.without [ "allOf" ] { fields with applicators = [] } in
      if not (supported local)
         || not (List.for_all (fun key ->
             List.mem key ([ "$schema"; "type"; "pattern"; "minLength";
                            "maxLength" ] @ Schema_json.annotations)) local.keys)
         || not (fields.types = None || fields.types = Some (Schema.Single Schema.String))
      then None
      else
        let branches = match fields.applicators with
          | [] -> Some []
          | [ (Schema.All_of, branches) ] -> Some branches
          | _ -> None in
        (match branches with
         | None -> None
         | Some branches ->
             let parts = List.map regular_parts branches in
             if List.for_all Option.is_some parts then
               Some (local :: List.concat_map Option.get parts)
             else None)
  | _ -> None

let typed_regular_parts schema =
  match regular_parts schema with
  | Some parts when List.exists
      (fun fields -> fields.Schema.types = Some (Schema.Single Schema.String)) parts -> Some parts
  | _ -> None

let explicit fields =
  match fields.Schema.enum with
  | Some _ as values -> values
  | None -> Option.map (fun value -> [ value ]) fields.const

let rec intersect a b =
  match (a, b) with
  | Schema.False, _ | _, Schema.False -> Schema.False
  | Schema.True, value | value, Schema.True -> value
  | Schema.Reference _, _ | _, Schema.Reference _ -> raise Not_mergeable
  | Schema.Assertions left, Schema.Assertions right
    when (left.applicators <> [] || right.applicators <> []
          || (left.pattern <> None && right.pattern <> None && left.pattern <> right.pattern))
         && Option.is_some (typed_regular_parts
              (Schema.Assertions { Schema.empty with keys = [ "allOf" ];
                applicators = [ (Schema.All_of, [ a; b ]) ] })) ->
      Schema.Assertions { Schema.empty with keys = [ "allOf" ];
        source = source a b; applicators = [ (Schema.All_of, [ a; b ]) ] }
  | Schema.Assertions left, Schema.Assertions right -> (
      let choice fields =
        match fields.Schema.applicators with
        | [ (((Schema.Any_of | Schema.One_of) as kind), branches) ] ->
            let base =
              Schema.without
                [ Schema.applicator_name kind ]
                { fields with applicators = [] }
            in
            Some (kind, branches, base)
        | _ -> None
      in
      let distribute kind branches base common =
        if not (supported base && supported common) then raise Not_mergeable;
        let common =
          intersect (Schema.Assertions base) (Schema.Assertions common)
        in
        Schema.Assertions
          {
            Schema.empty with
            keys = [ Schema.applicator_name kind ];
            source = source a b;
            applicators =
              [
                (kind, List.map (fun branch -> intersect common branch) branches);
              ];
          }
      in
      match (choice left, choice right) with
      | Some (kind, branches, base), None when right.applicators = [] ->
          distribute kind branches base right
      | None, Some (kind, branches, base) when left.applicators = [] ->
          distribute kind branches base left
      | _ -> (
          let finite =
            match explicit left with
            | Some _ as xs -> xs
            | None -> explicit right
          in
          match finite with
          | Some candidates ->
              (* Keep all candidates and all assertions for the existing exact AOT
             finite checker; no semantic alternative is selected here. *)
              Schema.Assertions
                {
                  Schema.empty with
                  keys = [ "enum"; "allOf" ];
                  enum = Some candidates;
                  applicators = [ (Schema.All_of, [ a; b ]) ];
                  source = source a b;
                }
          | None ->
              if not (supported left && supported right) then
                raise Not_mergeable;
              let types = intersect_types left.types right.types in
              if types = Some (Schema.Union []) then Schema.False
              else Schema.Assertions (merge_fields a b left right types)))

and merge_fields a b left right types =
  let extra fields = Option.value fields.Schema.additional_properties ~default:Schema.True in
  let left_names = List.map fst left.Schema.properties in
  let names = left_names @ List.filter
      (fun name -> not (List.mem name left_names))
      (List.map fst right.Schema.properties) in
  let property fields name =
    Option.value (List.assoc_opt name fields.Schema.properties) ~default:(extra fields)
  in
  let item fields index =
    if index < List.length fields.Schema.prefix_items then List.nth fields.prefix_items index
    else Option.value fields.items ~default:Schema.True
  in
  let prefix_length = max (List.length left.prefix_items) (List.length right.prefix_items) in
  let contains, min_contains, max_contains =
    match (left.contains, right.contains) with
    | None, None -> (None, None, None)
    | Some _, None -> (left.contains, left.min_contains, left.max_contains)
    | None, Some _ -> (right.contains, right.min_contains, right.max_contains)
    | Some a, Some b ->
        (Some (same a b),
         Some (max (Option.value left.min_contains ~default:1)
                   (Option.value right.min_contains ~default:1)),
         combine min left.max_contains right.max_contains)
  in
  { Schema.empty with
    keys = union left.keys right.keys; source = source a b;
    types; dialect = combine same left.dialect right.dialect;
    numeric = Numeric_constraints.intersect left.numeric right.numeric;
    min_length = combine max left.min_length right.min_length;
    max_length = combine min left.max_length right.max_length;
    pattern = combine same left.pattern right.pattern;
    properties = List.map (fun name -> (name, intersect (property left name) (property right name))) names;
    required = union left.required right.required;
    additional_properties = combine intersect left.additional_properties right.additional_properties;
    property_names = combine intersect left.property_names right.property_names;
    min_properties = combine max left.min_properties right.min_properties;
    max_properties = combine min left.max_properties right.max_properties;
    prefix_items = List.init prefix_length (fun i -> intersect (item left i) (item right i));
    items = combine intersect left.items right.items;
    min_items = combine max left.min_items right.min_items;
    max_items = combine min left.max_items right.max_items;
    unique_items = left.unique_items || right.unique_items;
    contains; min_contains; max_contains }

let deterministic a b =
  try Some (intersect a b) with Not_mergeable -> None

let conjunction fields =
  let presence_branch = function
    | Schema.Assertions branch ->
        List.for_all
          (fun key -> key = "required" || List.mem key Schema_json.annotations)
          branch.keys
    | _ -> false
  in
  match fields.Schema.applicators with
  | [ (Schema.All_of, _) ]
    when Option.is_some (typed_regular_parts (Schema.Assertions fields)) -> None
  | [ (Schema.All_of, branches) ] when Finite_literal.candidates fields = None ->
      let base = Schema.Assertions (Schema.without [ "allOf" ] { fields with applicators = [] }) in
      (try Some (List.fold_left intersect base branches) with Not_mergeable -> None)
  | [ (((Schema.Any_of | Schema.One_of) as kind), branches) ]
    when not (fields.types = Some (Schema.Single Schema.Object)
              && List.for_all presence_branch branches)
         && List.exists
           (fun key -> key <> Schema.applicator_name kind && key <> "$schema"
                       && not (List.mem key Schema_json.annotations))
           fields.keys ->
      (* Ordinary siblings constrain every branch. Reuse the exact linear
         distribution already used for an explicit conjunction with one choice.
         Pure choices and presence-only choices retain their existing exact
         constructors (the latter must synthesize exclusive field sets). *)
      (try Some (intersect (Schema.Assertions fields) (Schema.Assertions Schema.empty))
       with Not_mergeable -> None)
  | _ -> None
