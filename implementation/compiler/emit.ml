open Plan
(** The single generator-plan JSON boundary. *)

let integer value = `Int value
let integers values = `List (List.map integer values)
let strings values = `List (List.map (fun value -> `String value) values)
let optional_integer = function None -> `Null | Some value -> integer value
let scalars values = `List (List.map Scalar.to_json values)
let booleans values = `List (List.map (fun value -> `Bool value) values)

let procedure_call value id =
  `Assoc [ "op", `String "call"; "procedure", integer id;
           "min_bytes", integer value.Plan.min_bytes ]

let rec encode register share (value : Plan.t) =
  match share value with
  | Some id -> procedure_call value id
  | None -> encode_body register share value

and encode_body register share (value : Plan.t) =
  let plan = encode register share in
  let fields =
    match value.node with
    | Call body ->
        [ ("op", `String "call"); ("procedure", integer (register body)) ]
    | Dictionary dictionary ->
        [
          ("op", `String "dictionary");
          ("property_counts", Option.fold ~none:`Null ~some:(fun (counts : Plan.dictionary_counts) ->
              `Assoc [ ("minimum", integer counts.minimum_keys);
                       ("maximum", integer counts.maximum_keys);
                       ("saturation", integer counts.saturation);
                       ("capacities", `List (List.map (fun capacity ->
                           integers (Array.to_list capacity.Finite_capacity.by_length)) counts.capacities)) ])
              dictionary.property_counts);
          ("required_keys", `List (List.map (fun (name, index) ->
              `Assoc [ ("key", `String name); ("domain", integer index) ]) dictionary.required_keys));
          ( "domains",
            `List
              (List.map
                 (fun domain ->
                   let key = domain.key_language in
                   `Assoc
                     [
                       ("pattern", `String key.pattern);
                       ( "transitions",
                         `List
                           (Array.to_list
                              (Array.map
                                 (fun row -> integers (Array.to_list row))
                                 key.automaton.transitions)) );
                       ( "accepting",
                         booleans (Array.to_list key.automaton.accepting) );
                       ("min_key_bytes", integer key.min_bytes);
                       ("key_schema_json", `String domain.key_schema_json);
                       ("value_schema_json", `String domain.value_schema_json);
                       ("value", plan domain.value_plan);
                     ])
                 dictionary.domains) );
        ]
    | Tuple tuple ->
        [
          ("op", `String "tuple");
          ("prefix", `List (List.map plan tuple.prefix));
          ("tail", Option.fold ~none:`Null ~some:plan tuple.tail);
          ("min_items", integer tuple.length_minimum);
          ("max_items", integer tuple.length_maximum);
        ]
    | Any_json -> [ ("op", `String "json") ]
    | Integer_choices values ->
        [ ("op", `String "literal_choices");
          ("wires", strings (List.map Z.to_string (Nonempty.to_list values))) ]
    | Literal_choices values ->
        [
          ("op", `String "literal_choices");
          ( "wires",
            strings (List.map Literal_value.wire (Nonempty.to_list values)) );
        ]
    | Finite values ->
        [
          ("op", `String "finite"); ("values", scalars (Nonempty.to_list values));
        ]
    | Number_value kind ->
        [ ("op", `String "number"); ("integer", `Bool (kind = Integer)) ]
    | Numeric_value numeric ->
        [
          ("op", `String "number_dfa");
          ( "integer_wire",
            `String
              (match numeric.integer_wire with
              | Numeric_language.Mathematical -> "mathematical"
              | Numeric_language.Digits_only -> "digits_only") );
          ("integer", `Bool numeric.integer);
          ("max_bytes", optional_integer numeric.max_bytes);
          ("constraints_json", `String numeric.constraints_json);
          ( "transitions",
            `List
              (Array.to_list
                 (Array.map
                    (fun row -> integers (Array.to_list row))
                    numeric.automaton.transitions)) );
          ("accepting", booleans (Array.to_list numeric.automaton.accepting));
        ]
    | String_value bounds ->
        [
          ("op", `String "string");
          ("min_chars", integer bounds.lower);
          ("max_chars", optional_integer bounds.upper);
        ]
    | Regular_string regular ->
        [
          ("op", `String "string_dfa");
          ("pattern", `String regular.pattern);
          ("min_chars", integer regular.min_chars);
          ("max_chars", optional_integer regular.max_chars);
          ("max_bytes", optional_integer regular.max_bytes);
          ( "transitions",
            `List
              (Array.to_list
                 (Array.map
                    (fun row -> integers (Array.to_list row))
                    regular.automaton.transitions)) );
          ("accepting", booleans (Array.to_list regular.automaton.accepting));
        ]
    | Array array ->
        [
          ("op", `String "array");
          ("min_items", integer array.item_count.lower);
          ("max_items", optional_integer array.item_count.upper);
          ( "item",
            match array.item with None -> `Null | Some item -> plan item );
        ]
    | Distinct_array array ->
        [
          ("op", `String "distinct_array");
          ( "item",
            `Assoc
              [
                ("op", `String "canonical_dfa");
                ( "shape",
                  `String
                    (match array.item.shape with
                    | Numeric true -> "integer"
                    | Numeric false -> "number"
                    | Text -> "string"
                    | Record -> "object"
                    | Other -> "json") );
                ("min_bytes", integer array.item.wire_minimum);
                ("max_bytes", integer array.item.wire_maximum);
                ("schema_json", `String array.item.schema_json);
                ( "transitions",
                  `List
                    (Array.to_list
                       (Array.map
                          (fun row -> integers (Array.to_list row))
                          array.item.wire_language.transitions)) );
                ( "accepting",
                  booleans (Array.to_list array.item.wire_language.accepting) );
              ] );
          ( "capacity_by_length",
            integers (Array.to_list array.capacity.by_length) );
          ("saturation", integer array.capacity.saturation);
          ("cost_by_count", integers array.cost_by_count);
          ("min_items", integer array.min_items);
          ("max_items", integer array.max_items);
        ]
    | Distinct_matching array ->
        [
          ("op", `String "distinct_matching_array");
          ( "matching_domain",
            Option.fold ~none:`Null
              ~some:(fun d -> plan (Plan.make (Distinct_array d)))
              array.matching_domain );
          ( "other_domain",
            Option.fold ~none:`Null
              ~some:(fun d -> plan (Plan.make (Distinct_array d)))
              array.other_domain );
          ("matching_schema", array.matching_predicate);
          ("min_contains", integer array.matching_minimum);
          ("max_contains", integer array.matching_maximum);
          ("min_items", integer array.count_minimum);
          ("max_items", integer array.count_maximum);
          ("cost_by_count", integers array.count_costs);
        ]
    | Unique_array array ->
        [
          ("op", `String "unique_array");
          ("values", scalars array.values);
          ("matching", booleans array.matching);
          ("min_contains", integer array.min_contains);
          ("max_contains", integer array.max_contains);
          ("cost_by_count", integers array.cost_by_count);
          ("min_items", integer array.min_items);
          ("max_items", integer array.max_items);
        ]
    | Matching_array array ->
        [
          ("op", `String "matching_array");
          ("values", scalars array.domain);
          ("matching", booleans array.matches);
          ("min_contains", integer array.match_count.lower);
          ("max_contains", optional_integer array.match_count.upper);
          ("min_items", integer array.length.lower);
          ("max_items", optional_integer array.length.upper);
        ]
    | Partitioned_array array ->
        [
          ("op", `String "partitioned_array");
          ( "matching_item",
            Option.fold ~none:`Null ~some:plan array.matching_item );
          ("other_item", Option.fold ~none:`Null ~some:plan array.other_item);
          ("matching_values", `List array.matching_values);
          ("matching_schema", Option.value array.matching_schema ~default:`Null);
          ( "matching_field",
            match array.matching_target with
            | Item_value -> `Null
            | Required_field name -> `String name );
          ("min_contains", integer array.match_bounds.lower);
          ("max_contains", optional_integer array.match_bounds.upper);
          ("min_items", integer array.length_bounds.lower);
          ("max_items", optional_integer array.length_bounds.upper);
        ]
    | Counted_object counted ->
        [
          ("op", `String "counted_object");
          ("slots", `List (List.map (slot register share) counted.record.slots));
          ("open", `Bool false);
          ("additional_value", `Null);
          ("declared_keys", strings counted.record.declared_keys);
          ("min_properties", integer counted.minimum_properties);
          ("max_properties", integer counted.maximum_properties);
          ("completion_costs", `List (List.map integers counted.completion_costs));
        ]
    | Object_merge parts ->
        [ ("op", `String "object_merge");
          ("parts", `List (List.map (fun (part : Plan.object_component) ->
              `Assoc [ ("owned_keys", strings part.owned_keys); ("open", `Bool part.open_keys);
                       ("plan", plan part.body) ]) parts)) ]
    | Object object_plan ->
        [
          ("op", `String "object");
          ("slots", `List (List.map (slot register share) object_plan.slots));
          ("open", `Bool (object_plan.additional <> Closed));
          ( "additional_value",
            match object_plan.additional with
            | Closed -> `Null
            | Open value -> plan value );
          ("declared_keys", strings object_plan.declared_keys);
        ]
    | Union branches ->
        [
          ("op", `String "union");
          ( "branches",
            `List
              (List.map
                 (fun (branch : Plan.branch) ->
                   `Assoc
                     [
                       ("option", branch.option_value);
                       ("plan", plan branch.alternative);
                     ])
                 (Nonempty.to_list branches)) );
        ]
    | Dispatch dispatch ->
        [
          ("op", `String "dispatch");
          ("controller", `String dispatch.controller);
          ( "branches",
            `List
              (List.map
                 (fun (branch : dispatch_branch) ->
                   `Assoc
                     [
                       ( "option",
                         match branch.value with
                         | Some (Literal_value.Number _) ->
                             `Assoc
                               [
                                 ( "serialized_json",
                                   `String (Json.to_string branch.choice) );
                               ]
                         | _ -> branch.choice );
                       ("present", `Bool (Option.is_some branch.value));
                       ( "value_wire",
                         match branch.value with
                         | None -> `Null
                         | Some value -> `String (Literal_value.wire value) );
                       ("plan", plan branch.continuation);
                     ])
                 (Nonempty.to_list dispatch.branches)) );
        ]
  in
  `Assoc (fields @ [ ("min_bytes", integer value.min_bytes) ])

and slot register share (slot : Plan.slot) =
  let plan = encode register share in
  let dependencies =
    match slot.requires with
    | None -> []
    | Some values -> [ ("requires", integers values) ]
  in
  `Assoc
    (dependencies
    @ [
        ("name", `String slot.name);
        ("required", `Bool slot.required);
        ("plan", plan slot.plan);
      ])

let plan value =
  encode (fun _ -> invalid_arg "Procedure calls require Emit.program")
    (fun _ -> None) value

module Identity = Hashtbl.Make (struct
  type t = Plan.t

  let equal a b = a == b
  let hash = Hashtbl.hash
end)

type prepared_leaf =
  | Number_domain of Numeric_language.compiled
  | String_domain of Regular_language.compiled

module Prepared_leaves = Hashtbl.Make (struct
  type t = prepared_leaf
  let equal a b = match a, b with
    | Number_domain x, Number_domain y -> x == y
    | String_domain x, String_domain y -> x == y
    | _ -> false
  let hash = Hashtbl.hash
end)

type leaf_use = Seen | Shared of int

type program = { entry : Json.t; procedures : Json.t list }

let program root =
  let ids = Identity.create 32 and leaves = Prepared_leaves.create 32 in
  let next = ref 0 and bodies = ref [] in
  let rec register body =
    match Identity.find_opt ids body with
    | Some id -> id
    | None ->
        (* Children are registered first. The serialized call graph is a DAG;
           a depth-specialized procedure can call only preceding procedures. *)
        let encoded = encode register share body in
        let id = !next in
        incr next;
        Identity.add ids body id;
        bodies := encoded :: !bodies;
        id
  and share value =
    let key = match value.Plan.node with
      | Numeric_value domain -> Some (Number_domain domain)
      | Regular_string domain -> Some (String_domain domain)
      | _ -> None in
    Option.bind key (fun key ->
        match Prepared_leaves.find_opt leaves key with
        | None ->
            (* Keep the first use inline, preserving standalone leaf artifacts.
               On repetition, serialize one shared body for all later uses.
               Lookup happens before transition arrays become JSON lists. *)
            Prepared_leaves.add leaves key Seen;
            None
        | Some (Shared id) -> Some id
        | Some Seen ->
            (* Bypass sharing at this leaf's root to avoid self-registration. *)
            let encoded = encode_body register share value in
            let id = !next in
            incr next;
            bodies := encoded :: !bodies;
            Prepared_leaves.replace leaves key (Shared id);
            Some id)
  in
  let entry = encode register share root in
  { entry; procedures = List.rev !bodies }
