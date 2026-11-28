open Diagnostic
open Literal_value

(* An explicit finite conjunct bounds the whole intersection. This is a
   complete candidate set, not a sample of witnesses. Do not infer such a
   bound from anyOf/oneOf: their other branches can contribute more values. *)
let candidates (xs : Schema.assertions) =
  let explicit (fields : Schema.assertions) =
    match fields.enum with
    | Some values -> Some values
    | None -> Option.map (fun value -> [ value ]) fields.const
  in
  match explicit xs with
  | Some _ as values -> values
  | None -> (
      match xs.applicators with
      | [ (Schema.All_of, branches) ] ->
          List.find_map
            (function Schema.Assertions fields -> explicit fields | _ -> None)
            branches
      | _ -> None)

let matches_type value = function
  | Schema.Null -> value = Null
  | Schema.Boolean -> ( match value with Boolean _ -> true | _ -> false)
  | Schema.String -> ( match value with String _ -> true | _ -> false)
  | Schema.Number -> ( match value with Number _ -> true | _ -> false)
  | Schema.Integer -> (
      match value with Number n -> Decimal.is_integer n | _ -> false)
  | Schema.Array -> ( match value with Array _ -> true | _ -> false)
  | Schema.Object -> ( match value with Object _ -> true | _ -> false)

let rec accepts path schema value =
  match schema with
  | Schema.Reference _ ->
      fail Construction_unavailable path
        "Finite validation through recursive references pending"
  | Schema.True -> true
  | Schema.False -> false
  | Schema.Assertions xs ->
      let supported =
        [
          "$schema";
          "type";
          "enum";
          "const";
          "minimum";
          "maximum";
          "exclusiveMinimum";
          "exclusiveMaximum";
          "multipleOf";
          "minLength";
          "maxLength";
          "pattern";
          "properties";
          "required";
          "minProperties";
          "maxProperties";
          "propertyNames";
          "additionalProperties";
          "dependentRequired";
          "items";
          "prefixItems";
          "minItems";
          "maxItems";
          "uniqueItems";
          "contains";
          "minContains";
          "maxContains";
          "allOf";
          "anyOf";
          "oneOf";
          "not";
          "if";
          "then";
          "else";
        ]
        @ Schema_json.annotations
      in
      List.iter
        (fun key ->
          if not (List.mem key supported) then
            fail Construction_unavailable
              (path ^ "/" ^ key)
              "Finite literal assertion checker pending")
        xs.keys;
      (match xs.dialect with
      | None
      | Some "https://json-schema.org/draft/2020-12/schema"
      | Some "https://json-schema.org/draft/2020-12/schema#" ->
          ()
      | _ ->
          fail Unsupported_dialect path
            "Finite literal requires a supported dialect");
      let typ =
        match xs.types with
        | None -> true
        | Some (Schema.Single t) -> matches_type value t
        | Some (Schema.Union ts) -> List.exists (matches_type value) ts
      in
      let same raw = equal value (of_json path raw) in
      let finite =
        Option.fold ~none:true ~some:(List.exists same) xs.enum
        && Option.fold ~none:true ~some:same xs.const
      in
      let local =
        match value with
        | Number n -> Numeric_constraints.accepts ~integer:false xs.numeric n
        | String text ->
            let length = Schema_json.chars path text in
            let bounds =
              length >= Option.value xs.min_length ~default:0
              && length <= Option.value xs.max_length ~default:max_int
            in
            let pattern =
              match xs.pattern with
              | None -> true
              | Some expression -> (
                  try
                    Regular_language.accepts_plan
                      (Regular_language.compile expression 0 None)
                      text
                  with
                  | Regular_language.Empty -> false
                  | Regular_language.Invalid message ->
                      fail Invalid_schema path message
                  | Regular_language.Unsupported message ->
                      fail Construction_unavailable path message)
            in
            bounds && pattern
        | Object fields ->
            let present name = List.mem_assoc name fields in
            let required = List.for_all present xs.required in
            let count = List.length fields in
            let bounds =
              count >= Option.value xs.min_properties ~default:0
              && count <= Option.value xs.max_properties ~default:max_int
            in
            let names =
              Option.fold ~none:true
                ~some:(fun rule ->
                  List.for_all
                    (fun (name, _) ->
                      accepts (path ^ "/propertyNames") rule (String name))
                    fields)
                xs.property_names
            in
            let children =
              List.map
                (fun (name, child) ->
                  let rule =
                    Option.value
                      (List.assoc_opt name xs.properties)
                      ~default:
                        (Option.value xs.additional_properties
                           ~default:Schema.True)
                  in
                  accepts
                    (path ^ "/properties/" ^ Schema_json.escape name)
                    rule child)
                fields
            in
            let dependencies =
              Option.fold ~none:true
                ~some:
                  (List.for_all (fun (name, names) ->
                       (not (present name)) || List.for_all present names))
                xs.dependent_required
            in
            required && bounds && names
            && List.for_all Fun.id children
            && dependencies
        | Array values ->
            let count = List.length values in
            let prefix = Array.of_list xs.prefix_items in
            let bounds =
              count >= Option.value xs.min_items ~default:0
              && count <= Option.value xs.max_items ~default:max_int
            in
            let children =
              List.mapi
                (fun i child ->
                  let keyword, rule =
                    if i < Array.length prefix then ("prefixItems", prefix.(i))
                    else ("items", Option.value xs.items ~default:Schema.True)
                  in
                  accepts
                    (path ^ "/" ^ keyword ^ "/" ^ string_of_int i)
                    rule child)
                values
            in
            let unique =
              (not xs.unique_items)
              || List.length
                   (List.sort_uniq String.compare (List.map wire values))
                 = count
            in
            let matching =
              match xs.contains with
              | None -> true
              | Some predicate ->
                  let matches =
                    List.map (accepts (path ^ "/contains") predicate) values
                  in
                  let count = List.length (List.filter Fun.id matches) in
                  count >= Option.value xs.min_contains ~default:1
                  && count <= Option.value xs.max_contains ~default:max_int
            in
            bounds && List.for_all Fun.id children && unique && matching
        | Null | Boolean _ -> true
      in
      let applicators =
        List.map
          (fun (kind, branches) ->
            let matches =
              List.map (fun branch -> accepts path branch value) branches
            in
            let count = List.length (List.filter Fun.id matches) in
            match kind with
            | Schema.All_of -> count = List.length branches
            | Schema.Any_of -> count > 0
            | Schema.One_of -> count = 1)
          xs.applicators
      in
      let negation =
        Option.fold ~none:true
          ~some:(fun rule -> not (accepts path rule value))
          xs.negated
      in
      let conditional =
        match xs.condition with
        | None -> true
        | Some guard ->
            let branch =
              if accepts path guard value then xs.consequent else xs.alternative
            in
            Option.fold ~none:true
              ~some:(fun rule -> accepts path rule value)
              branch
      in
      typ && finite && local
      && List.for_all Fun.id applicators
      && negation && conditional

let compile ?numeric_profile path schema candidates =
  let seen = Hashtbl.create 16 in
  let values =
    List.filter
      (fun value ->
        let key = wire value in
        if Hashtbl.mem seen key then false
        else (
          Hashtbl.add seen key ();
          true))
      (List.map (of_json path) candidates)
  in
  let valid = List.filter (accepts path schema) values in
  if valid = [] then
    fail Unsatisfiable_schema path
      "No enumerated candidate satisfies the schema";
  let bounded =
    match numeric_profile with
    | None -> valid
    | Some profile -> List.filter (within_profile profile) valid
  in
  if bounded = [] then
    fail No_instance_within_limits path
      "Enumerated values exceed the numeric profile";
  bounded
