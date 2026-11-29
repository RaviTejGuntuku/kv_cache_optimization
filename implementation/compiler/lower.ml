let ( + ) = Checked_size.add
let ( * ) = Checked_size.mul

open Diagnostic
open Schema_json

type key_filter =
  | All_names
  | Allowed_names of Regular_language.compiled
  | No_names
  | Names_exceed_limits

type conditional_choice = Missing | Known of Json.t | Other_strings of Schema.t

let min_bytes = Plan.minimum_bytes

let nonempty path values =
  match Plan.Nonempty.of_list values with
  | Some values -> values
  | None -> fail Unsatisfiable_schema path "Empty alternatives"

let scalar path value =
  match Plan.Scalar.of_json value with
  | Some value -> value
  | None ->
      fail Construction_unavailable path
        "Non-scalar literal constructor pending"

let finite path values =
  Plan.make (Plan.Finite (nonempty path (List.map (scalar path) values)))

let finite_values path (plan : Plan.t) =
  match plan.node with
  | Plan.Finite values ->
      List.map Plan.Scalar.to_json (Plan.Nonempty.to_list values)
  | _ -> fail Construction_unavailable path "Expected a finite value domain"

let is_finite (plan : Plan.t) =
  match plan.node with Plan.Finite _ -> true | _ -> false

let literal_domain path (plan : Plan.t) =
  match plan.node with
  | Plan.Integer_choices values -> Some (List.map
      (fun value -> Literal_value.Number (Decimal.of_string (Z.to_string value)))
      (Plan.Nonempty.to_list values))
  | Plan.Literal_choices values -> Some (Plan.Nonempty.to_list values)
  | Plan.Finite values ->
      Some
        (List.map
           (fun value -> Literal_value.of_json path (Plan.Scalar.to_json value))
           (Plan.Nonempty.to_list values))
  | _ -> None

let presence_alternatives (xs : Schema.assertions) =
  let name = function
    | Schema.Assertions branch
      when List.for_all
             (fun key -> key = "required" || List.mem key annotations)
             branch.keys -> (
        Some (List.sort_uniq String.compare branch.required))
    | _ -> None
  in
  match (xs.types, xs.applicators) with
  | ( Some (Schema.Single Schema.Object),
      [ (((Schema.Any_of | Schema.One_of) as kind), branches) ] )
    when branches <> [] ->
      let names = List.map name branches in
      if List.for_all Option.is_some names
         && (kind = Schema.Any_of || List.for_all
               (function Some [ _ ] -> true | _ -> false) names) then
        Some (kind, List.map Option.get names)
      else None
  | _ -> None

(* An isolated positive presence disjunction needs one overlapping alternative
   per member, not an enumeration of all nonempty subsets. Other member fields
   remain optional in every alternative. *)
let positive_presence_group (xs : Schema.assertions) =
  match presence_alternatives { xs with types = Some (Schema.Single Schema.Object) } with
  | Some (Schema.Any_of, names) when List.for_all (function [ _ ] -> true | _ -> false) names -> true
  | _ -> false

let rec contains_positive_presence_group = function
  | Schema.Assertions fields -> positive_presence_group fields
      || Option.fold ~none:false ~some:contains_positive_presence_group fields.consequent
      || Option.fold ~none:false ~some:contains_positive_presence_group fields.alternative
  | _ -> false

let bounds lower upper : Plan.bounds =
  { lower; upper = (if upper = max_int then None else Some upper) }

(* Empty alternatives caused by representation limits are not proofs that the
   original schema is unsatisfiable. Preserve that distinction when pruning. *)
let collect_alternatives inputs build =
  List.fold_right
    (fun input (plans, unsatisfiable, limited) ->
      try
        match build input with
        | None -> (plans, unsatisfiable, limited)
        | Some plan -> (plan :: plans, unsatisfiable, limited)
      with
      | Failure_code (Unsatisfiable_schema, _, _) -> (plans, true, limited)
      | Failure_code ((No_instance_within_limits | Empty_within_generation_domain), _, _) ->
          (plans, unsatisfiable, true))
    inputs ([], false, false)

(* In schema mode operational failures propagate before these combinators.
   A consumed limit failure is therefore proved emptiness inside the explicit
   generation profile, not permission to drop a resource failure. *)
let empty_domain_code () =
  if !Diagnostic.schema_preserving then Empty_within_generation_domain
  else No_instance_within_limits

let empty_alternatives path limited message =
  fail
    (if limited then empty_domain_code () else Unsatisfiable_schema)
    path message

(* Prepared domains are immutable after construction. Include every language
   parameter in the key so a shared cache cannot cross profile or wire modes. *)
type numeric_domain_cache =
  (Numeric_language.integer_wire * Numeric_profile.t option * bool
   * Numeric_constraints.t, Numeric_language.compiled) Hashtbl.t

let create_numeric_domain_cache () = Hashtbl.create 16

type string_domain_cache =
  (string * int * int option, Regular_language.compiled) Hashtbl.t

let create_string_domain_cache () = Hashtbl.create 16

type context = {
  integer_wire : Numeric_language.integer_wire;
  reference : string -> string -> Plan.t;
  max_output_bytes : int;
  default_max_value_bytes : int option;
  default_max_items : int option;
  default_max_properties : int option;
  default_max_key_bytes : int option;
  numeric_profile : Numeric_profile.t option;
  numeric_domains : numeric_domain_cache;
  string_domains : string_domain_cache;
}

let numeric_domain context ~integer constraints =
  let key = (context.integer_wire, context.numeric_profile, integer, constraints) in
  match Hashtbl.find_opt context.numeric_domains key with
  | Some domain -> domain
  | None ->
      let domain =
        Numeric_language.compile ~integer_wire:context.integer_wire ?profile:context.numeric_profile ~integer
          constraints
      in
      Hashtbl.add context.numeric_domains key domain;
      domain

(* Regex compilation depends only on these three inputs. Partition/exclusion
   constructors allocate new automata rather than modifying a prepared domain.
   Cache successes only: call-site diagnostics retain their own schema paths. *)
let string_domain context pattern minimum maximum =
  let key = pattern, minimum, maximum in
  match Hashtbl.find_opt context.string_domains key with
  | Some domain -> domain
  | None ->
      let domain = Regular_language.compile pattern minimum maximum in
      Hashtbl.add context.string_domains key domain;
      domain

let rec unique_item_contains_array (plan : Plan.t) =
  let rec literal = function
    | Literal_value.Array _ -> true
    | Literal_value.Object fields -> List.exists (fun (_, value) -> literal value) fields
    | _ -> false in
  match plan.node with
  | Plan.Array _ | Plan.Tuple _ | Plan.Unique_array _ | Plan.Distinct_array _
  | Plan.Distinct_matching _ | Plan.Matching_array _ | Plan.Partitioned_array _ -> true
  | Plan.Object record | Plan.Counted_object { record; _ } ->
      List.exists (fun (slot : Plan.slot) -> unique_item_contains_array slot.plan) record.slots
  | Plan.Object_merge parts -> List.exists (fun (part : Plan.object_component) -> unique_item_contains_array part.body) parts
  | Plan.Dictionary dictionary -> List.exists (fun (domain : Plan.dictionary_domain) -> unique_item_contains_array domain.value_plan) dictionary.domains
  | Plan.Union branches -> List.exists (fun (branch : Plan.branch) -> unique_item_contains_array branch.alternative) (Plan.Nonempty.to_list branches)
  | Plan.Dispatch dispatch -> List.exists (fun (branch : Plan.dispatch_branch) -> unique_item_contains_array branch.continuation) (Plan.Nonempty.to_list dispatch.branches)
  | Plan.Call body -> unique_item_contains_array body
  | Plan.Literal_choices values -> List.exists literal (Plan.Nonempty.to_list values)
  | _ -> false

let distinct_array context path lower upper schema child =
  if unique_item_contains_array child then
    fail Unsupported_combination path "Unique item domains containing arrays are outside the supported subset";
  if !Diagnostic.schema_preserving && upper = max_int then
    fail Resource_profile_unavailable path
      "Unbounded distinct array needs an explicit item-count profile";
  let item =
    try
      Canonical_plan.compile ~numeric_profile:context.numeric_profile
        ~max_bytes:context.max_output_bytes ~schema:(Schema.source schema) child
    with Canonical_plan.Unsupported message ->
      fail Construction_unavailable path message
  in
  (* Bound only an otherwise unbounded output language. Never rewrite schema
     predicates: canonicalization has already selected the item domain. *)
  let item =
    match context.default_max_value_bytes,
          Regular_language.maximum_bytes item.wire_language with
    | Some maximum, None ->
        let maximum = if !Diagnostic.schema_preserving then
          let required = Option.value
              (Finite_capacity.minimum_length_for ~count:(max 1 lower) item.wire_language)
              ~default:item.wire_minimum in
          max maximum required
        else maximum in
        { item with wire_maximum = min maximum item.wire_maximum }
    | _ -> item
  in
  if item.wire_minimum > item.wire_maximum then
    if !Diagnostic.schema_preserving then
      fail Resource_profile_unavailable path "Distinct item exceeds its execution profile"
    else if lower = 0 then
      Plan.make (Plan.Array { item_count = bounds 0 0; item = None })
    else
      fail No_instance_within_limits path "Distinct item cannot fit byte budget"
  else
    let possible =
      min upper
        (max 0 ((context.max_output_bytes - 1) / (item.wire_minimum + 1)))
    in
    if !Diagnostic.schema_preserving && possible < upper then
      fail Resource_profile_unavailable path "Distinct count exceeds the cost representation";
    let capacity =
      Finite_capacity.compute ~max_bytes:item.wire_maximum
        ~saturation:(2 * max 1 possible)
        item.wire_language
    in
    let costs =
      (Distinct_costs.compile ~max_items:possible
         ~max_bytes:context.max_output_bytes ~min_contains:0 ~max_contains:0
         ~matching:None ~other:(Some capacity))
        .cost_by_count |> Array.to_list |> List.filter_map Fun.id
    in
    let maximum = List.length costs - 1 in
    if lower > maximum then
      fail No_instance_within_limits path
        "Distinct item capacity or output budget cannot satisfy minItems";
    Plan.make
      (Plan.Distinct_array
         {
           item;
           capacity;
           cost_by_count = costs;
           min_items = lower;
           max_items = maximum;
         })

let distinct_matching_array context path xs
    (partitions : Plan.partitioned_array) =
  let item_schema = Option.value xs.Schema.items ~default:Schema.True in
  let lower = partitions.length_bounds.lower in
  let upper = Option.value partitions.length_bounds.upper ~default:max_int in
  let minimum =
    List.filter_map (Option.map min_bytes)
      [ partitions.matching_item; partitions.other_item ]
    |> List.fold_left min max_int
  in
  let possible =
    if minimum = max_int then 0
    else min upper (max 0 ((context.max_output_bytes - 1) / (minimum + 1)))
  in
  let domain child =
    Option.bind child (fun child ->
        match
          (distinct_array context path 0 possible item_schema child).Plan.node
        with
        | Plan.Array _ -> None
        | Plan.Distinct_array d ->
            let capacity =
              Finite_capacity.compute ~max_bytes:d.item.wire_maximum
                ~saturation:(2 * max 1 possible)
                d.item.wire_language
            in
            Some { d with capacity }
        | _ -> assert false)
  in
  let matching_domain = domain partitions.matching_item
  and other_domain = domain partitions.other_item in
  let low = partitions.match_bounds.lower
  and high =
    min possible (Option.value partitions.match_bounds.upper ~default:possible)
  in
  let costs =
    Distinct_costs.compile ~max_items:possible
      ~max_bytes:context.max_output_bytes ~min_contains:low ~max_contains:high
      ~matching:
        (Option.map
           (fun (d : Plan.distinct_array) -> d.capacity)
           matching_domain)
      ~other:
        (Option.map (fun (d : Plan.distinct_array) -> d.capacity) other_domain)
  in
  let last = ref (-1) in
  Array.iteri
    (fun i -> function Some _ -> last := i | None -> ())
    costs.cost_by_count;
  if lower > !last then
    fail No_instance_within_limits path
      "Distinct matching capacity or budget cannot satisfy array bounds";
  Plan.make
    (Plan.Distinct_matching
       {
         matching_domain;
         other_domain;
         matching_predicate = Schema.source (Option.get xs.contains);
         matching_minimum = low;
         matching_maximum = high;
         count_costs =
           Array.to_list (Array.sub costs.cost_by_count 0 (!last + 1))
           |> List.map (Option.value ~default:(-1));
         count_minimum = lower;
         count_maximum = !last;
       })

let rec lower_schema context path schema =
  match schema with
  | Schema.Reference target -> context.reference path target
  | Schema.False -> fail Unsatisfiable_schema path "False schema"
  | Schema.True -> Plan.make Plan.Any_json
  | Schema.Assertions xs when Option.is_some (Finite_literal.candidates xs) ->
      let candidates = Option.get (Finite_literal.candidates xs) in
      let values =
        Finite_literal.compile ?numeric_profile:context.numeric_profile path
          schema candidates
      in
      if context.integer_wire = Numeric_language.Digits_only
         && xs.types = Some (Schema.Single Schema.Integer) then (
        let digits = List.filter_map (function
            | Literal_value.Number value ->
                let coefficient, exponent = match String.split_on_char 'e' (Decimal.to_string value) with
                  | [ coefficient ] -> coefficient, Z.zero
                  | [ coefficient; exponent ] -> coefficient, Z.of_string exponent
                  | _ -> assert false in
                let length = Z.add (Z.of_int (String.length coefficient)) exponent in
                if Z.compare length (Z.of_int context.max_output_bytes) > 0 then (
                  if !Diagnostic.schema_preserving then
                    fail Resource_profile_unavailable path "Integer literal exceeds the wire representation";
                  None)
                else Some (Decimal.floor value)
            | _ -> assert false) values in
        if digits = [] then fail No_instance_within_limits path
            "Integer literals exceed the digit-wire byte budget";
        Plan.make (Plan.Integer_choices (nonempty path digits)))
      else (
      let scalar_value = function
        | Literal_value.Null -> Some Plan.Scalar.Null
        | Literal_value.Boolean b -> Some (Plan.Scalar.Boolean b)
        | Literal_value.String s -> Some (Plan.Scalar.String s)
        | _ -> None
      in
      let scalars = List.map scalar_value values in
      if List.for_all Option.is_some scalars then
        Plan.make (Plan.Finite (nonempty path (List.map Option.get scalars)))
      else Plan.make (Plan.Literal_choices (nonempty path values)))
  | Schema.Assertions xs when xs.dependent_required <> None
      && contains_positive_presence_group (Schema.Assertions xs) ->
      fail Unsupported_combination path "Presence groups coupled to dependencies are outside policy"
  | Schema.Assertions xs when Option.is_some (Presence_formula.partition xs) ->
      lower_presence_formula context path xs (Option.get (Presence_formula.partition xs))
  | Schema.Assertions xs when xs.condition <> None
      && (match xs.applicators with
          | [ ((Schema.Any_of | Schema.One_of), branches) ] ->
              List.for_all (function
                | Schema.True | Schema.False -> true
                | Schema.Assertions branch -> branch.condition = None && branch.applicators = []
                | Schema.Reference _ -> false) branches
          | _ -> false) ->
      (* A finite local controller is resolved first. Its residual has no if;
         exact intersection can then distribute ordinary siblings into the one
         choice. This does not admit composed conditions/applicators. *)
      lower_conditional context path xs
  | Schema.Assertions xs when Option.is_some (presence_alternatives xs) ->
      lower_presence context path xs (Option.get (presence_alternatives xs))
  | Schema.Assertions xs when Option.is_some (Independent_conditionals.partition xs) ->
      let parts = Option.get (Independent_conditionals.partition xs) in
      Plan.make (Plan.Object_merge (List.map (fun (part : Independent_conditionals.component) ->
          { Plan.owned_keys = part.names; open_keys = part.open_keys;
            body = lower_schema context path (Normalize.schema part.schema) }) parts))
  | Schema.Assertions xs when xs.applicators <> []
      && Option.is_some (Intersection.typed_regular_parts (Schema.Assertions xs)) ->
      lower_regular_intersection context path
        (Option.get (Intersection.typed_regular_parts (Schema.Assertions xs)))
  | Schema.Assertions xs when xs.applicators <> [] ->
      lower_applicator context path xs
  | Schema.Assertions xs
    when match xs.types with Some (Schema.Union _) -> true | _ -> false ->
      lower_union context path xs
  | Schema.Assertions xs when xs.types = None &&
      List.exists (fun key -> Schema.has key xs)
        [ "properties"; "patternProperties"; "required"; "additionalProperties";
          "propertyNames"; "minProperties"; "maxProperties"; "dependentRequired";
          "items"; "prefixItems"; "minItems"; "maxItems"; "uniqueItems";
          "contains"; "minContains"; "maxContains";
          "minLength"; "maxLength"; "pattern"; "minimum"; "maximum";
          "exclusiveMinimum"; "exclusiveMaximum"; "multipleOf" ] ->
      lower_union context path { xs with types = Some (Schema.Union
        [ Schema.Null; Schema.Boolean; Schema.Number; Schema.String;
          Schema.Array; Schema.Object ]) }
  | Schema.Assertions xs when xs.condition <> None
      && xs.dependent_required = None && xs.negated = None ->
      lower_conditional context path xs
  | Schema.Assertions xs when xs.min_properties <> None || xs.max_properties <> None ->
      lower_counted_object context path xs
  | Schema.Assertions xs when xs.dependent_required <> None ->
      lower_dependencies context path xs
  | Schema.Assertions xs when xs.negated <> None ->
      lower_negation context path xs
  | Schema.Assertions xs when xs.condition <> None ->
      lower_conditional context path xs
  | Schema.Assertions xs when xs.property_names <> None ->
      lower_property_names context path xs
  | Schema.Assertions xs when Schema.has "prefixItems" xs ->
      lower_tuple context path xs
  | Schema.Assertions xs when Schema.has "patternProperties" xs ->
      lower_dictionary context path xs
  | Schema.Assertions xs
    when (match xs.types with
           | Some (Schema.Single (Schema.Number | Schema.Integer)) -> true
           | _ -> false)
         && (context.numeric_profile <> None
            || List.exists
                 (fun key -> Schema.has key xs)
                 [
                   "minimum";
                   "maximum";
                   "exclusiveMinimum";
                   "exclusiveMaximum";
                   "multipleOf";
                 ]) -> (
      let allowed =
        [
          "type";
          "minimum";
          "maximum";
          "exclusiveMinimum";
          "exclusiveMaximum";
          "multipleOf";
          "$schema";
        ]
        @ annotations
      in
      List.iter
        (fun key ->
          if not (List.mem key allowed) then
            fail Construction_unavailable
              (path ^ "/" ^ key)
              "Numeric assertion intersection pending")
        xs.keys;
      (match xs.dialect with
      | None
      | Some "https://json-schema.org/draft/2020-12/schema"
      | Some "https://json-schema.org/draft/2020-12/schema#" ->
          ()
      | _ ->
          fail Unsupported_dialect path
            "First slice supports Draft 2020-12 only");
      if Numeric_constraints.interval_empty xs.numeric then
        fail Unsatisfiable_schema path "Empty exact numeric interval";
      try
        Plan.make
          (Plan.Numeric_value
             (numeric_domain context
                ~integer:(xs.types = Some (Schema.Single Schema.Integer))
                xs.numeric))
      with
      | Numeric_language.Empty | Regular_language.Empty ->
          fail
            (if context.numeric_profile = None then Unsatisfiable_schema
             else No_instance_within_limits)
            path "Empty numeric domain within representation limits"
      | Numeric_language.Unsupported message ->
          fail Construction_unavailable path message
      | Invalid_argument message -> fail Construction_unavailable path message)
  | Schema.Assertions xs -> (
      (match xs.types with
      | Some (Schema.Single (Schema.Number | Schema.Integer))
        when Numeric_constraints.interval_empty xs.numeric ->
          fail Unsatisfiable_schema path "Empty exact numeric interval"
      | _ -> ());
      List.iter
        (fun k ->
          if
            not
              (List.mem k
                 ([
                    "type";
                    "enum";
                    "const";
                    "properties";
                    "required";
                    "additionalProperties";
                    "$schema";
                    "minLength";
                    "maxLength";
                    "pattern";
                    "items";
                    "minItems";
                    "maxItems";
                    "uniqueItems";
                    "contains";
                    "minContains";
                    "maxContains";
                  ]
                 @ annotations))
          then
            fail Construction_unavailable
              (path ^ "/" ^ k)
              "Keyword not implemented in finite slice")
        xs.keys;
      (match xs.dialect with
      | None
      | Some "https://json-schema.org/draft/2020-12/schema"
      | Some "https://json-schema.org/draft/2020-12/schema#" ->
          ()
      | Some _ ->
          fail Unsupported_dialect path
            "First slice supports Draft 2020-12 only");
      let lower = Option.value xs.min_length ~default:0
      and upper = Option.value xs.max_length ~default:max_int in
      let typ = xs.types in
      if
        typ <> Some (Schema.Single Schema.Array)
        && List.exists
             (fun k -> Schema.has k xs)
             [ "items"; "minItems"; "maxItems" ]
      then fail Construction_unavailable path "Mixed array assertions pending";
      let values =
        match (xs.enum, xs.const) with
        | Some vs, c ->
            Some
              (match c with None -> vs | Some v -> List.filter (( = ) v) vs)
        | None, Some v -> Some [ v ]
        | None, None -> (
            match typ with
            | Some (Schema.Single Schema.Boolean) ->
                Some [ `Bool false; `Bool true ]
            | Some (Schema.Single Schema.Null) -> Some [ `Null ]
            | _ -> None)
      in
      if
        Schema.has "pattern" xs && values = None
        && typ <> Some (Schema.Single Schema.String)
      then
        fail Construction_unavailable (path ^ "/pattern")
          "Finite/mixed pattern intersections pending";
      match values with
      | Some vs ->
          if List.exists (fun v -> not (is_scalar v)) vs then
            fail Construction_unavailable path
              "Only string/bool/null finite domains implemented";
          if
            List.exists
              (fun k ->
                List.mem k [ "properties"; "required"; "additionalProperties" ])
              xs.keys
          then
            fail Construction_unavailable path
              "Mixed finite domain and object assertions pending";
          let fits v =
            match (typ, v) with
            | None, _ -> true
            | Some (Schema.Single Schema.String), `String _ -> true
            | Some (Schema.Single Schema.Boolean), `Bool _ -> true
            | Some (Schema.Single Schema.Null), `Null -> true
            | _ -> false
          in
          let pattern_filter =
            match xs.pattern with
            | None -> fun _ -> true
            | Some pattern -> (
                try
                  let plan =
                    string_domain context pattern lower
                      (if upper = max_int then None else Some upper)
                  in
                  fun value ->
                    match value with
                    | `String text -> Regular_language.accepts_plan plan text
                    | _ -> true
                with
                | Regular_language.Empty -> (
                    function `String _ -> false | _ -> true)
                | Regular_language.Invalid message ->
                    fail Invalid_schema (path ^ "/pattern") message
                | Regular_language.Unsupported message ->
                    fail Construction_unavailable (path ^ "/pattern") message)
          in
          let vs =
            List.filter
              (fun v ->
                fits v && pattern_filter v
                &&
                match v with
                | `String s ->
                    let n = chars path s in
                    n >= lower && n <= upper
                | _ -> true)
              vs
          in
          if vs = [] then fail Unsatisfiable_schema path "Empty intersection";
          finite path vs
      | None
        when typ = None
             && List.for_all
                  (fun k -> k = "$schema" || List.mem k annotations)
                  xs.keys ->
          Plan.make Plan.Any_json
      | None when typ = Some (Schema.Single Schema.String) -> (
          if
            List.exists
              (fun k ->
                List.mem k [ "properties"; "required"; "additionalProperties" ])
              xs.keys
          then
            fail Construction_unavailable path
              "Mixed string and object assertions pending";
          if lower > upper then
            fail Unsatisfiable_schema path "Empty string length interval";
          if lower > context.max_output_bytes then
            fail No_instance_within_limits path
              "Minimum string exceeds maximum supported byte budget";
          match xs.pattern with
          | None -> Plan.make (Plan.String_value (bounds lower upper))
          | Some pattern -> (
              try
                Plan.make
                  (Plan.Regular_string
                     (string_domain context pattern lower
                        (if upper = max_int then None else Some upper)))
              with
              | Regular_language.Empty ->
                  fail Unsatisfiable_schema path "Empty regular string language"
              | Regular_language.Invalid message ->
                  fail Invalid_schema (path ^ "/pattern") message
              | Regular_language.Unsupported message ->
                  fail Construction_unavailable (path ^ "/pattern") message))
      | None when typ = Some (Schema.Single Schema.Array) ->
          let lower = Option.value xs.min_items ~default:0
          and upper = Option.value xs.max_items
              ~default:(let value = Option.value context.default_max_items ~default:max_int in
                if !Diagnostic.schema_preserving then max (max (Option.value xs.min_items ~default:0)
                  (if xs.contains = None then 0 else Option.value xs.min_contains ~default:1)) value else value) in
          if lower > upper then
            fail (if xs.max_items = None then No_instance_within_limits
                  else Unsatisfiable_schema) path "Empty array length interval";
          if
            List.exists
              (fun k -> List.mem k [ "properties"; "required" ])
              xs.keys
          then
            fail Construction_unavailable path
              "Mixed array/object assertions pending";
          let item = Option.value xs.items ~default:Schema.True in
          let child, limited =
            try (Some (lower_schema context (path ^ "/items") item), false) with
            | Failure_code (Unsatisfiable_schema, _, _) when lower = 0 ->
                (None, false)
            | Failure_code ((No_instance_within_limits | Empty_within_generation_domain), _, _) when lower = 0 ->
                (None, true)
          in
          if
            child = None && Schema.has "contains" xs
            && Option.value xs.min_contains ~default:1 > 0
          then
            empty_alternatives path limited
              "Empty item domain cannot supply a required match";
          let upper = if child = None then 0 else upper in
          if
            xs.unique_items
            && (not (Schema.has "contains" xs))
            && match child with Some p -> not (is_finite p) | None -> false
          then distinct_array context path lower upper item (Option.get child)
          else if xs.contains <> None &&
            (match child with Some p -> not (is_finite p) | None -> false) then
            lower_partitioned_array context path xs lower upper item (Option.get child)
          else if (xs.unique_items || Schema.has "contains" xs) && child <> None
          then (
            let p = Option.get child in
            if not (is_finite p) then
              fail Construction_unavailable path
                "Nonfinite uniqueness/matching constructor pending";
            let values =
              finite_values path p
              |> List.stable_sort (fun a b -> compare (bytes a) (bytes b))
            in
            let matching =
              match xs.contains with
              | Some (Schema.Reference _) ->
                  fail Construction_unavailable path
                    "Recursive matching predicates pending"
              | None | Some Schema.False -> []
              | Some Schema.True -> values
              | Some (Schema.Assertions predicate) -> (
                  let candidates =
                    match predicate.enum with
                    | None -> values
                    | Some vs -> List.filter (fun v -> List.mem v vs) values
                  in
                  if candidates = [] then []
                  else
                    let constrained =
                      Schema.Assertions
                        (Schema.with_keys [ "enum" ]
                           { predicate with enum = Some candidates })
                    in
                    try
                      let q =
                        lower_schema context (path ^ "/contains") constrained
                      in
                      if not (is_finite q) then
                        fail Construction_unavailable path
                          "Matching predicate lacks a finite-domain constructor";
                      finite_values path q
                    with Failure_code (Unsatisfiable_schema, _, _) -> [])
            in
            if not xs.unique_items then (
              let low = Option.value xs.min_contains ~default:1
              and high = Option.value xs.max_contains ~default:max_int in
              let others =
                List.filter (fun v -> not (List.mem v matching)) values
              in
              let lower = max lower low in
              let upper = if others = [] then min upper high else upper in
              if low > high || lower > upper || (matching = [] && low > 0) then
                fail Unsatisfiable_schema path
                  "Matching capacities cannot satisfy the array";
              let lo = if others = [] then lower else low
              and hi = if matching = [] then 0 else min lower high in
              if lo > hi then
                fail Unsatisfiable_schema path "No feasible matching count";
              let cheapest vs =
                List.fold_left min max_int (List.map bytes vs)
              in
              let mc = cheapest matching and uc = cheapest others in
              let k = if mc < uc then hi else lo in
              let term n c =
                if n = 0 then 0
                else if n > context.max_output_bytes / c then
                  fail No_instance_within_limits path
                    "Minimum array exceeds supported byte budget"
                else n * c
              in
              let cost =
                2 + max 0 (lower - 1) + term k mc + term (lower - k) uc
              in
              Plan.make
                (Plan.Matching_array
                   {
                     domain = List.map (scalar path) values;
                     matches =
                       List.map (fun value -> List.mem value matching) values;
                     match_count = bounds low high;
                     length = bounds lower upper;
                     minimum_cost = cost;
                   }))
            else
              let low_matches = Option.value xs.min_contains ~default:1
              and high_matches =
                Option.value xs.max_contains ~default:(List.length values)
              in
              let low_matches, high_matches =
                if Schema.has "contains" xs then (low_matches, high_matches)
                else (0, List.length values)
              in
              let others =
                List.filter (fun v -> not (List.mem v matching)) values
              in
              let prefix vs =
                Array.of_list
                  (List.rev
                     (List.fold_left
                        (fun sums v -> (List.hd sums + bytes v) :: sums)
                        [ 0 ] vs))
              in
              let matched = List.filter (fun v -> List.mem v matching) values in
              let mp = prefix matched and up = prefix others in
              let m = List.length matched and u = List.length others in
              let lower = max lower low_matches
              and upper = min upper (u + min m high_matches) in
              if low_matches > high_matches || low_matches > m || lower > upper
              then
                fail Unsatisfiable_schema path
                  "Distinct matching capacities cannot satisfy the array";
              let costs =
                List.init (upper + 1) (fun n ->
                    let lo = max low_matches (n - u)
                    and hi = min high_matches (min n m) in
                    if lo > hi then -1
                    else
                      let best = ref max_int in
                      for k = lo to hi do
                        best :=
                          min !best (2 + max 0 (n - 1) + mp.(k) + up.(n - k))
                      done;
                      !best)
              in
              Plan.make
                (Plan.Unique_array
                   {
                     values = List.map (scalar path) values;
                     matching =
                       List.map (fun value -> List.mem value matching) values;
                     min_contains = low_matches;
                     max_contains = high_matches;
                     cost_by_count = costs;
                     min_items = lower;
                     max_items = upper;
                   }))
          else
            let cost =
              match child with
              | None -> 2
              | Some p ->
                  let m = min_bytes p in
                  if lower > 0 && lower > (context.max_output_bytes - 1) / (m + 1) then
                    fail No_instance_within_limits path
                      "Minimum array exceeds maximum supported byte budget";
                  if lower = 0 then 2 else 1 + (lower * (m + 1))
            in
            ignore cost;
            Plan.make
              (Plan.Array { item_count = bounds lower upper; item = child })
      | None
        when typ = Some (Schema.Single Schema.Number)
             || typ = Some (Schema.Single Schema.Integer) ->
          if
            List.exists
              (fun k ->
                List.mem k [ "properties"; "required"; "additionalProperties" ])
              xs.keys
          then
            fail Construction_unavailable path
              "Mixed numeric and object assertions pending";
          Plan.make
            (Plan.Number_value
               (if typ = Some (Schema.Single Schema.Integer) then Plan.Integer
                else Plan.Number))
      | None ->
          if typ <> Some (Schema.Single Schema.Object) then
            fail Construction_unavailable path "Nonfinite value domain pending";
          let extra_schema =
            Option.value xs.additional_properties ~default:Schema.True
          in
          let additional, additional_limited =
            try
              (Plan.Open
                 (lower_schema context
                    (path ^ "/additionalProperties")
                    extra_schema), false)
            with
            | Failure_code (Unsatisfiable_schema, _, _) -> (Plan.Closed, false)
            | Failure_code
                ((No_instance_within_limits | Empty_within_generation_domain), _, _) ->
                (Plan.Closed, true)
          in
          let props = xs.properties in
          let req = xs.required in
          let undeclared =
            List.filter (fun k -> not (List.mem_assoc k props)) req
          in
          if undeclared <> [] && additional = Plan.Closed then
            fail (if additional_limited then empty_domain_code () else Unsatisfiable_schema) path
              "Required undeclared key is forbidden";
          let props =
            props @ List.map (fun k -> (k, extra_schema)) undeclared
          in
          let slots =
            List.filter_map
              (fun (key, sub) ->
                let required = List.mem key req in
                try
                  let p =
                    lower_schema context
                      (path ^ "/properties/" ^ escape key)
                      sub
                  in
                  Some
                    ({ Plan.name = key; required; plan = p; requires = None }
                      : Plan.slot)
                with
                | Failure_code
                    ((Unsatisfiable_schema | No_instance_within_limits | Empty_within_generation_domain), _, _)
                when not required
                ->
                  None)
              props
          in
          (* Required facts give later optional-field decisions their record context.
      JSON object order is not semantic; preserve order within both partitions. *)
          let mandatory, optional =
            List.partition (fun (s : Plan.slot) -> s.required) slots
          in
          let slots = mandatory @ optional in
          Plan.make
            (Plan.Object
               { slots; additional; declared_keys = List.map fst props }))

and lower_counted_object context path (xs : Schema.assertions) =
  if xs.dependent_required <> None || xs.condition <> None
  then fail Construction_unavailable path
      "Property counts with dependencies or conditional dispatch pending";
  let base = Schema.without [ "minProperties"; "maxProperties" ]
      { xs with min_properties = None; max_properties = None } in
  if xs.additional_properties <> Some Schema.False || xs.pattern_properties <> [] then (
    let dictionary = match (lower_dictionary context path base).Plan.node with
      | Plan.Dictionary dictionary -> dictionary
      | _ -> assert false
    in
    let minimum = max (List.length dictionary.required_keys)
        (Option.value xs.min_properties ~default:0) in
    let maximum = match xs.max_properties with
      | Some value -> value
      | None when !Diagnostic.schema_preserving ->
          (match context.default_max_properties with
           | Some value -> max minimum value
           | None -> fail Resource_profile_unavailable path
               "Unbounded counted dictionary needs an explicit property-count profile")
      | None -> max_int in
    let counts = Dictionary_counts.compile ?key_bytes:context.default_max_key_bytes
        ~path ~max_bytes:context.max_output_bytes ~minimum ~maximum dictionary in
    Plan.make (Plan.Dictionary { dictionary with property_counts = Some counts }))
  else (
  let record =
    match (lower_schema context path (Schema.Assertions base)).Plan.node with
    | Plan.Object record -> record
    | _ -> fail Construction_unavailable path
        "Property counts require an independent named-field plan"
  in
  let minimum = Option.value xs.min_properties ~default:0 in
  let maximum = min (List.length record.slots)
      (Option.value xs.max_properties ~default:max_int) in
  let fields = List.map (fun (slot : Plan.slot) ->
      (slot.required, String.length (Json.canonical_string slot.name)
         + 1 + min_bytes slot.plan)) record.slots in
  let completion_costs = Object_counts.compile ~minimum ~maximum fields in
  if List.hd (List.hd completion_costs) < 0 then (
    let limited = List.exists (fun (name, child) ->
        not (List.exists (fun (slot : Plan.slot) -> slot.name = name) record.slots)
        && (try ignore (lower_schema context path child); false with
            | Failure_code ((No_instance_within_limits | Empty_within_generation_domain), _, _) -> true
            | Failure_code (Unsatisfiable_schema, _, _) -> false)) xs.properties in
    fail (if limited then empty_domain_code () else Unsatisfiable_schema)
      path "No permitted field count has a feasible completion");
  Plan.make (Plan.Counted_object { record; minimum_properties = minimum;
      maximum_properties = maximum; completion_costs }))

and lower_property_names context path (xs : Schema.assertions) =
  let rule = Option.get xs.property_names in
  let base =
    Schema.without [ "propertyNames" ] { xs with property_names = None }
  in
  if xs.additional_properties = Some Schema.False && xs.pattern_properties = []
  then (
    let allowed name =
      try
        ignore (Finite_literal.compile (path ^ "/propertyNames") rule [ `String name ]);
        true
      with Failure_code (Unsatisfiable_schema, _, _) -> false
    in
    if List.exists (fun name -> not (allowed name)) xs.required then
      fail Unsatisfiable_schema path "Required property name is forbidden";
    let properties = List.filter (fun (name, _) -> allowed name) xs.properties in
    lower_schema context path (Schema.Assertions { base with properties }))
  else lower_dictionary context path xs

and lower_key_filter context path rule =
    let string_rule =
      let specialize fields =
        Normalize.schema
          (Schema.Assertions (Schema.with_keys [ "type" ]
             { fields with types = Some (Schema.Single Schema.String) }))
      in
      match rule with
      | Schema.True -> specialize Schema.empty
      | Schema.False -> Schema.False
      | Schema.Reference _ ->
          fail Construction_unavailable path "Recursive property-name predicates pending"
      | Schema.Assertions fields ->
          let admits_string =
            match fields.types with
            | None -> true
            | Some (Schema.Single kind) -> kind = Schema.String
            | Some (Schema.Union kinds) -> List.mem Schema.String kinds
          in
          if admits_string then specialize fields else Schema.False
    in
    try
      let key_plan = lower_schema context (path ^ "/propertyNames") string_rule in
      let canonical =
        Canonical_plan.compile ~numeric_profile:None
          ~max_bytes:context.max_output_bytes ~schema:(Schema.source rule) key_plan
      in
      Allowed_names
        (Regular_language.of_wire_expression ~pattern:"" ~min_chars:0 ~max_chars:None
           (Regular_language.Automaton canonical.wire_language))
    with
    | Failure_code (Unsatisfiable_schema, _, _) | Regular_language.Empty -> No_names
    | Failure_code (No_instance_within_limits, _, _) -> Names_exceed_limits
    | Canonical_plan.Unsupported message | Regular_language.Unsupported message ->
        fail Construction_unavailable path message

and lower_dictionary context path xs =
  if
    xs.types <> Some (Schema.Single Schema.Object)
  then
    fail Construction_unavailable path
      "Pattern dictionary requires an object";
  List.iter
    (fun key ->
      if
        not
          (List.mem key
             ([
                "type";
                "patternProperties";
                "propertyNames";
                "additionalProperties";
                "properties";
                "required";
                "$schema";
              ]
             @ annotations))
      then
        fail Construction_unavailable path
          "Pattern dictionary assertion combination pending")
    xs.keys;
  (match xs.dialect with
  | None
  | Some "https://json-schema.org/draft/2020-12/schema"
  | Some "https://json-schema.org/draft/2020-12/schema#" ->
      ()
  | _ ->
      fail Unsupported_dialect path "Pattern dictionary requires Draft 2020-12");
  let keyed =
    List.filter_map
      (fun (pattern, child) ->
        try Some (string_domain context pattern 0 None, child) with
        | Regular_language.Empty -> None
        | Regular_language.Invalid message -> fail Invalid_schema path message
        | Regular_language.Unsupported message ->
            fail Construction_unavailable path message)
      xs.pattern_properties
  in
  let rec disjoint = function
    | [] -> ()
    | (key, _) :: rest ->
        List.iter
          (fun (other, _) ->
            if
              Regular_language.intersects key.Regular_language.automaton
                other.Regular_language.automaton
            then
              fail Unsupported_combination path
                "Overlapping pattern key languages")
          rest;
        disjoint rest
  in
  disjoint keyed;
  List.iter (fun (name, _) ->
      if List.exists (fun (key, _) -> Regular_language.accepts_plan key name) keyed then
        fail Unsupported_combination path "Declared property overlaps a pattern key language")
    xs.properties;
  (* Check required names semantically before applying representation limits. *)
  Option.iter (fun rule ->
      List.iter (fun name ->
          ignore (Finite_literal.compile (path ^ "/propertyNames") rule [ `String name ]))
        xs.required) xs.property_names;
  let filter = Option.fold ~none:All_names
      ~some:(lower_key_filter context path) xs.property_names in
  List.iter (fun name ->
      match filter with
      | Names_exceed_limits ->
          fail No_instance_within_limits path "Required key exceeds the key representation limits"
      | Allowed_names language when not (Regular_language.accepts_plan language name) ->
          fail No_instance_within_limits path "Required key exceeds the key representation limits"
      | _ -> ()) xs.required;
  let limited_keys = ref [] in
  let lower_domain at key_schema (key_language, child) =
        let filtered = match filter with
          | All_names -> Some key_language
          | No_names | Names_exceed_limits -> None
          | Allowed_names language ->
              fst (Regular_language.partition key_language language.automaton)
        in
        Option.bind filtered (fun key_language ->
        let key_schema = match xs.property_names with
          | None -> key_schema
          | Some rule -> obj [ ("allOf", `List [key_schema; Schema.source rule]) ]
        in
        try
          Some
            {
              Plan.key_language;
              key_schema_json = Json.to_string key_schema;
              value_schema_json = Json.to_string (Schema.source child);
              value_plan =
                lower_schema context at child;
            }
        with
        | Failure_code ((No_instance_within_limits | Empty_within_generation_domain), _, _) ->
            limited_keys := key_language :: !limited_keys; None
        | Failure_code (Unsatisfiable_schema, _, _) -> None)
  in
  let domains = List.filter_map (fun ((key, _) as entry) ->
      lower_domain (path ^ "/patternProperties/" ^ escape key.Regular_language.pattern)
        (obj [ ("type", `String "string"); ("pattern", `String key.pattern) ]) entry) keyed in
  let named = List.filter_map (fun (name, child) ->
      let language = Regular_language.of_wire_expression ~pattern:"" ~min_chars:0 ~max_chars:None
          (Canonical_string.literal (Json.canonical_string name)) in
      lower_domain (path ^ "/properties/" ^ escape name)
        (obj [ ("const", `String name) ]) (language, child)) xs.properties in
  let additional =
    if xs.additional_properties = Some Schema.False then []
    else
      (* Subtract every pattern, including those with impossible value domains.
         Such keys are forbidden, not rescued by additionalProperties. *)
      let remaining = List.fold_left (fun remaining (key, _) ->
          Option.bind remaining (fun language ->
              snd (Regular_language.partition language key.Regular_language.automaton)))
          (Some (string_domain context "" 0 None)) keyed in
      let remaining = Option.bind remaining (fun language ->
          try Some (Regular_language.exclude_strings language (List.map fst xs.properties))
          with Regular_language.Empty -> None) in
      match remaining with
      | None -> []
      | Some key_language ->
          let child = Option.value xs.additional_properties ~default:Schema.True in
          let excluded = List.map (fun (key, _) ->
            obj [ ("pattern", `String key.Regular_language.pattern) ]) keyed
            @ List.map (fun (name, _) -> obj [ ("const", `String name) ]) xs.properties in
          let key_schema = obj (("type", `String "string") ::
            if excluded = [] then [] else [ ("not", obj [ ("anyOf", `List excluded) ]) ]) in
          Option.to_list (lower_domain (path ^ "/additionalProperties") key_schema (key_language, child))
  in
  let domains = named @ domains @ additional in
  let required_keys = List.map (fun name ->
      let rec find index = function
        | [] ->
            fail (if List.exists (fun key -> Regular_language.accepts_plan key name) !limited_keys
                  then empty_domain_code () else Unsatisfiable_schema)
              path "Required key has no feasible value domain"
        | (domain : Plan.dictionary_domain) :: rest ->
            if Regular_language.accepts_plan domain.key_language name then index
            else find (index + 1) rest
      in (name, find 0 domains)) xs.required in
  Plan.make (Plan.Dictionary { domains; required_keys; property_counts = None })

and lower_dependencies context path xs =
  if xs.types <> Some (Schema.Single Schema.Object) then
    fail Construction_unavailable path "Mixed-type dependencies pending";
  let deps = Option.get xs.dependent_required in
  (* Every name mentioned by a presence implication gets a structural slot.
     Its original extra-value schema still applies, and the name is excluded
     from subsequent dynamic-key choices. No dependency can be bypassed there. *)
  let names =
    List.sort_uniq String.compare
      (List.concat_map (fun (trigger, required) -> trigger :: required) deps)
  in
  let extra_schema =
    Option.value xs.additional_properties ~default:Schema.True
  in
  let promoted =
    List.filter_map
      (fun name ->
        if List.mem_assoc name xs.properties then None
        else Some (name, extra_schema))
      names
  in
  let xs = { xs with properties = xs.properties @ promoted } in
  let plan =
    lower_schema context path
      (Schema.Assertions
         (Schema.without [ "dependentRequired" ]
            { xs with dependent_required = None }))
  in
  let object_plan =
    match plan.node with
    | Plan.Object object_plan -> object_plan
    | _ ->
        fail Construction_unavailable path
          "Dependencies interacting with dispatch pending"
  in
  let slots = object_plan.slots in
  let slot_names = List.map (fun (s : Plan.slot) -> s.name) slots in
  let closure start =
    let rec visit seen key =
      if List.mem key seen then seen
      else
        List.fold_left visit (key :: seen)
          (Option.value (List.assoc_opt key deps) ~default:[])
    in
    List.fold_left visit [] start
  in
  let mandatory =
    slots
    |> List.filter (fun (s : Plan.slot) -> s.required)
    |> List.map (fun (s : Plan.slot) -> s.name)
    |> closure
  in
  List.iter
    (fun key ->
      if not (List.mem key slot_names) then (
        (* A declared optional field may have been removed by its numeric limits.
         Re-expose its exact failure rather than relabeling it unsatisfiable. *)
        Option.iter
          (fun schema ->
            ignore
              (lower_schema context (path ^ "/properties/" ^ escape key) schema))
          (List.assoc_opt key xs.properties);
        fail Unsatisfiable_schema path
          "Required dependency reaches a forbidden or undeclared property"))
    mandatory;
  let slots =
    List.filter
      (fun (s : Plan.slot) ->
        List.for_all (fun k -> List.mem k slot_names) (closure [ s.name ]))
      slots
  in
  let slots =
    List.map
      (fun (s : Plan.slot) -> { s with required = List.mem s.name mandatory })
      slots
  in
  let required, optional =
    List.partition (fun (s : Plan.slot) -> s.required) slots
  in
  let slots = required @ optional in
  let indices = List.mapi (fun i (s : Plan.slot) -> (s.name, i)) slots in
  let slots =
    List.map
      (fun (s : Plan.slot) ->
        {
          s with
          requires =
            Some
              (List.map
                 (fun key -> List.assoc key indices)
                 (closure [ s.name ]));
        })
      slots
  in
  Plan.make (Plan.Object { object_plan with slots })

and lower_negation context path xs =
  let base = Schema.without [ "not" ] { xs with negated = None } in
  match Option.get xs.negated with
  | Schema.False -> lower_schema context path (Schema.Assertions base)
  | Schema.True -> fail Unsatisfiable_schema path "Negation of true"
  | Schema.Assertions { keys = [ "required" ]; required; _ }
    when base.types = Some (Schema.Single Schema.Object) -> (
      match required with
      | [] -> fail Unsatisfiable_schema path "Negation of empty required set"
      | [ name ] ->
          let properties =
            if List.mem_assoc name base.properties then
              List.map
                (fun (key, value) ->
                  (key, if key = name then Schema.False else value))
                base.properties
            else base.properties @ [ (name, Schema.False) ]
          in
          lower_schema context path
            (Schema.Assertions
               (Schema.with_keys [ "properties" ] { base with properties }))
      | _ ->
          fail Construction_unavailable path
            "Joint field exclusion constructor pending")
  | Schema.Assertions { keys = [ "const" ]; const = Some value; _ } ->
      lower_finite_exclusion context path base [ value ]
  | Schema.Assertions { keys = [ "enum" ]; enum = Some values; _ } ->
      lower_finite_exclusion context path base values
  | _ ->
      fail Construction_unavailable path
        "Only finite exclusions or one forbidden object field are implemented"

and lower_finite_exclusion context path base excluded =
  let plan = lower_schema context path (Schema.Assertions base) in
  if is_finite plan then (
    let values =
      finite_values path plan
      |> List.filter (fun v -> not (List.mem v excluded))
    in
    if values = [] then
      fail Unsatisfiable_schema path "Exclusion empties the finite domain";
    finite path values)
  else if List.for_all (function `String _ -> true | _ -> false) excluded then
    exclude_string_plan context path plan excluded
  else
    match plan.node with
    | Plan.Numeric_value _ | Plan.Number_value _ -> (
        let integer =
          match plan.node with
          | Plan.Numeric_value numeric -> numeric.integer
          | Plan.Number_value kind -> kind = Plan.Integer
          | _ -> assert false
        in
        let values =
          List.filter_map
            (fun value ->
              match Literal_value.of_json path value with
              | Literal_value.Number value
                when (not integer) || Decimal.is_integer value ->
                  Some value
              | _ -> None)
            excluded
        in
        if values = [] then plan
        else
          try
            let numeric =
              match plan.node with
              | Plan.Numeric_value numeric -> numeric
              | Plan.Number_value _ ->
                  if context.numeric_profile = None then
                    fail Construction_unavailable path
                      "Primitive numeric exclusions require explicit numeric \
                       limits";
                  numeric_domain context ~integer Numeric_constraints.empty
              | _ -> assert false
            in
            Plan.make
              (Plan.Numeric_value
                 (Numeric_language.exclude ?profile:context.numeric_profile
                    numeric values))
          with
          | Numeric_language.Empty | Regular_language.Empty ->
              fail
                (if context.numeric_profile = None then Unsatisfiable_schema
                 else No_instance_within_limits)
                path "Numeric exclusions empty the represented domain"
          | Numeric_language.Unsupported message
          | Regular_language.Unsupported message ->
              fail Construction_unavailable path message)
    | Plan.String_value _ | Plan.Regular_string _ ->
        exclude_string_plan context path plan
          (List.filter (function `String _ -> true | _ -> false) excluded)
    | _ ->
        fail Construction_unavailable path
          "Non-string exclusion requires a finite domain"

and exclude_string_plan context path plan excluded =
  match plan.node with
  | Plan.Call body ->
      Plan.make (Plan.Call (exclude_string_plan context path body excluded))
  | Plan.String_value length -> (
      let values =
        List.filter_map (function `String s -> Some s | _ -> None) excluded
      in
      if values = [] then plan
      else
        try
          let language =
            Regular_language.of_wire_expression ~pattern:""
              ~min_chars:length.lower ~max_chars:length.upper
              (Canonical_string.expression ~minimum:length.lower
                 ~maximum:length.upper)
          in
          Plan.make
            (Plan.Regular_string
               (Regular_language.exclude_strings language values))
        with Regular_language.Empty ->
          fail Unsatisfiable_schema path "Exclusion empties the string domain")
  | Plan.Regular_string language -> (
      let values =
        List.filter_map (function `String s -> Some s | _ -> None) excluded
      in
      try
        Plan.make
          (Plan.Regular_string
             (Regular_language.exclude_strings language values))
      with Regular_language.Empty ->
        fail Unsatisfiable_schema path "Exclusion empties the string domain")
  | Plan.Finite _ ->
      let values =
        finite_values path plan
        |> List.filter (fun v -> not (List.mem v excluded))
      in
      finite path values
  | Plan.Integer_choices _ -> plan
  | Plan.Literal_choices values ->
      let kept =
        Plan.Nonempty.to_list values
        |> List.filter (function
          | Literal_value.String text -> not (List.mem (`String text) excluded)
          | _ -> true)
      in
      Plan.make (Plan.Literal_choices (nonempty path kept))
  | Plan.Any_json ->
      let union =
        lower_union context path
          {
            Schema.empty with
            types =
              Some
                (Schema.Union
                   [
                     Schema.Null;
                     Schema.Boolean;
                     Schema.Number;
                     Schema.String;
                     Schema.Array;
                     Schema.Object;
                   ]);
          }
      in
      exclude_string_plan context path union excluded
  | Plan.Union branches ->
      let live, _, limited =
        collect_alternatives (Plan.Nonempty.to_list branches)
          (fun (branch : Plan.branch) ->
            Some
              {
                branch with
                alternative =
                  exclude_string_plan context path branch.alternative excluded;
              })
      in
      if live = [] then
        empty_alternatives path limited "String exclusions empty the domain";
      Plan.make (Plan.Union (nonempty path live))
  | Plan.Number_value _ | Plan.Numeric_value _ | Plan.Array _ | Plan.Tuple _
  | Plan.Object _ | Plan.Object_merge _ | Plan.Counted_object _ | Plan.Dictionary _ | Plan.Unique_array _
  | Plan.Distinct_array _ | Plan.Distinct_matching _ | Plan.Matching_array _ | Plan.Partitioned_array _ ->
      plan
  | Plan.Dispatch _ ->
      fail Construction_unavailable path "Exclusion from dispatch pending"

and lower_partitioned_array context path xs lower upper item child =
  let predicate = Option.get xs.Schema.contains in
  let target, predicate, item, child, wrap, record_predicate =
    match (predicate, item, child.Plan.node) with
    | ( Schema.Assertions guard,
        Schema.Assertions item_fields,
        Plan.Object object_plan )
      when guard.properties <> [] ->
        if
          item_fields.applicators <> []
          || item_fields.condition <> None
          || item_fields.negated <> None
        then
          fail Construction_unavailable path
            "Matching record item must have resolved structural assertions";
        let name, predicate =
          match guard.properties with
          | [ pair ] -> pair
          | _ ->
              fail Construction_unavailable path
                "Matching record predicates require one scalar field"
        in
        if
          (not
             (List.for_all
                (fun key ->
                  List.mem key
                    ([ "type"; "properties"; "required" ] @ annotations))
                guard.keys))
          || guard.types <> None
             && guard.types <> Some (Schema.Single Schema.Object)
          || List.exists (( <> ) name) guard.required
        then
          fail Construction_unavailable path
            "Matching record guard shape pending";
        let slot =
          List.find_opt
            (fun (slot : Plan.slot) -> slot.name = name)
            object_plan.slots
        in
        let slot =
          match slot with
          | Some slot -> slot
          | _ ->
              fail Construction_unavailable path
                "Matching record field must have a declared item domain"
        in
        if
          List.exists
            (fun (slot : Plan.slot) -> slot.requires <> None)
            object_plan.slots
        then
          fail Construction_unavailable path
            "Matching record dependencies pending";
        let field_schema =
          Option.value
            (List.assoc_opt name item_fields.properties)
            ~default:
              (Option.value item_fields.additional_properties
                 ~default:Schema.True)
        in
        let optional = not slot.required in
        let absent_matches = not (List.mem name guard.required) in
        let wrap matching alternative =
          let allow_absent = optional && matching = absent_matches in
          match alternative with
          | None when not allow_absent -> None
          | _ ->
              Some
                (Plan.make
                   (Plan.Object
                      {
                        object_plan with
                        slots =
                          List.filter_map
                            (fun (slot : Plan.slot) ->
                              if slot.name <> name then Some slot
                              else
                                Option.map
                                  (fun plan ->
                                    { slot with plan; required = not allow_absent })
                                  alternative)
                            object_plan.slots;
                      }))
        in
        ( (if optional then Plan.Item_value else Plan.Required_field name),
          predicate,
          field_schema,
          slot.plan,
          wrap,
          (if optional then Some (Schema.source (Option.get xs.contains)) else None) )
    | _ -> (Plan.Item_value, predicate, item, child, (fun _ plan -> plan), None)
  in
  let candidates =
    match predicate with
    | Schema.Assertions fields -> Finite_literal.candidates fields
    | _ -> None
  in
  let rec numeric_plan (plan : Plan.t) =
    match plan.node with
    | Plan.Call body -> numeric_plan body
    | Plan.Numeric_value numeric -> Some numeric
    | Plan.Number_value kind when context.numeric_profile <> None ->
        Some
          (numeric_domain context ~integer:(kind = Plan.Integer)
             Numeric_constraints.empty)
    | _ -> None
  in
  let matching_values, matching_schema, matching, other =
    match (numeric_plan child, candidates) with
    | Some numeric, Some candidates ->
        let values =
          (try Finite_literal.compile (path ^ "/contains") predicate candidates
           with Failure_code (Unsatisfiable_schema, _, _) -> [])
          |> List.filter_map (function
            | Literal_value.Number value -> Some value
            | _ -> None)
        in
        let other =
          try
            Some
              (Numeric_language.exclude ?profile:context.numeric_profile numeric
                 values)
          with Numeric_language.Empty | Regular_language.Empty -> None
        in
        let matching =
          match other with
          | None -> Some numeric
          | Some other -> snd (Numeric_language.partition numeric other)
        in
        let plan =
          Option.map (fun numeric -> Plan.make (Plan.Numeric_value numeric))
        in
        ([], Some (Schema.source predicate), plan matching, plan other)
    | Some numeric, None ->
        let specialized =
          match predicate with
          | Schema.False -> Schema.False
          | Schema.Reference _ ->
              fail Construction_unavailable path
                "Recursive matching predicate specialization pending"
          | Schema.True ->
              Schema.Assertions
                {
                  Schema.empty with
                  keys = [ "type" ];
                  types = Some (Schema.Single Schema.Number);
                }
          | Schema.Assertions fields -> (
              let kinds =
                match fields.types with
                | None -> [ Schema.Number ]
                | Some (Schema.Single kind) -> [ kind ]
                | Some (Schema.Union kinds) -> kinds
              in
              let kind =
                if List.mem Schema.Number kinds then Some Schema.Number
                else if List.mem Schema.Integer kinds then Some Schema.Integer
                else None
              in
              match kind with
              | None -> Schema.False
              | Some kind ->
                  Normalize.schema
                    (Schema.Assertions
                       (Schema.with_keys [ "type" ]
                          { fields with types = Some (Schema.Single kind) })))
        in
        let predicate_plan =
          try
            let plan = lower_schema context (path ^ "/contains") specialized in
            match numeric_plan plan with
            | Some numeric -> Some numeric
            | None ->
                fail Construction_unavailable path
                  "Numeric matching predicate requires a numeric DFA"
          with
          | Failure_code
              ((Unsatisfiable_schema | No_instance_within_limits), _, _)
          ->
            None
        in
        let matching, other =
          match predicate_plan with
          | None -> (None, Some numeric)
          | Some predicate -> Numeric_language.partition numeric predicate
        in
        let plan =
          Option.map (fun numeric -> Plan.make (Plan.Numeric_value numeric))
        in
        ([], Some (Schema.source predicate), plan matching, plan other)
    | _, Some candidates ->
        let matching_values =
          (try Finite_literal.compile (path ^ "/contains") predicate candidates
           with Failure_code (Unsatisfiable_schema, _, _) -> [])
          |> List.map (function
            | Literal_value.String text -> `String text
            | _ ->
                fail Construction_unavailable path
                  "Non-string matching partition pending")
        in
        let matching =
          try
            Some
              (lower_schema context (path ^ "/contains")
                 (Schema.Assertions
                    {
                      Schema.empty with
                      keys = [ "enum"; "allOf" ];
                      enum = Some matching_values;
                      applicators = [ (Schema.All_of, [ item ]) ];
                    }))
          with Failure_code (Unsatisfiable_schema, _, _) -> None
        in
        let other =
          try
            Some
              (exclude_string_plan context (path ^ "/items") child
                 matching_values)
          with Failure_code (Unsatisfiable_schema, _, _) -> None
        in
        (matching_values, None, matching, other)
    | _, None ->
        let rec string_language (plan : Plan.t) =
          match plan.node with
          | Plan.Call body -> string_language body
          | Plan.Regular_string language -> language
          | Plan.String_value bounds ->
              Regular_language.of_wire_expression ~pattern:""
                ~min_chars:bounds.lower ~max_chars:bounds.upper
                (Canonical_string.expression ~minimum:bounds.lower
                   ~maximum:bounds.upper)
          | _ ->
              fail Construction_unavailable path
                "Regular matching partitions currently require string items"
        in
        let language = string_language child in
        let specialized =
          match predicate with
          | Schema.True ->
              Schema.Assertions
                {
                  Schema.empty with
                  keys = [ "type" ];
                  types = Some (Schema.Single Schema.String);
                }
          | Schema.False -> Schema.False
          | Schema.Reference _ ->
              fail Construction_unavailable path
                "Recursive matching predicate specialization pending"
          | Schema.Assertions fields ->
              let admits =
                match fields.types with
                | None -> true
                | Some (Schema.Single kind) -> kind = Schema.String
                | Some (Schema.Union kinds) -> List.mem Schema.String kinds
              in
              if not admits then Schema.False
              else
                Normalize.schema
                  (Schema.Assertions
                     (Schema.with_keys [ "type" ]
                        {
                          fields with
                          types = Some (Schema.Single Schema.String);
                        }))
        in
        let predicate_language =
          try
            Some
              (string_language
                 (lower_schema context (path ^ "/contains") specialized))
          with Failure_code (Unsatisfiable_schema, _, _) -> None
        in
        let matching, other =
          match predicate_language with
          | None -> (None, Some language)
          | Some predicate ->
              Regular_language.partition language predicate.automaton
        in
        let plan =
          Option.map (fun language -> Plan.make (Plan.Regular_string language))
        in
        ([], Some (Schema.source predicate), plan matching, plan other)
  in
  let matching = wrap true matching and other = wrap false other in
  let matching_schema =
    match record_predicate with Some _ -> record_predicate | None -> matching_schema
  in
  let low = Option.value xs.min_contains ~default:1
  and high = Option.value xs.max_contains ~default:max_int in
  let lower = max lower low in
  let upper = if other = None then min upper high else upper in
  if low > high || lower > upper || (matching = None && low > 0) then
    fail
      (if numeric_plan child <> None && context.numeric_profile <> None then
         No_instance_within_limits
       else Unsatisfiable_schema)
      path "Matching partitions cannot satisfy array bounds";
  let lo = if other = None then lower else low
  and hi = if matching = None then 0 else min lower high in
  if lo > hi then fail Unsatisfiable_schema path "No feasible matching count";
  let cheapest = Option.fold ~none:max_int ~some:min_bytes in
  let mc = cheapest matching and uc = cheapest other in
  let k = if mc < uc then hi else lo in
  let term count cost =
    if count = 0 then 0
    else if count > context.max_output_bytes / cost then
      fail No_instance_within_limits path
        "Matching array cannot fit the output budget"
    else count * cost
  in
  if lower > context.max_output_bytes then
    fail No_instance_within_limits path
      "Matching array length cannot fit the output budget";
  let cost = 2 + max 0 (lower - 1) + term k mc + term (lower - k) uc in
  if cost > context.max_output_bytes then
    fail No_instance_within_limits path
      "Matching array cannot fit the output budget";
  let partitions : Plan.partitioned_array =
    {
      matching_item = matching;
      other_item = other;
      matching_values;
      matching_schema;
      matching_target = target;
      match_bounds = bounds low high;
      length_bounds = bounds lower upper;
      partition_minimum_cost = cost;
    }
  in
  if xs.unique_items then distinct_matching_array context path xs partitions
  else Plan.make (Plan.Partitioned_array partitions)

and lower_tuple context path xs =
  if xs.types <> Some (Schema.Single Schema.Array) then
    fail Construction_unavailable path
      "Positional constructor requires array type";
  if xs.unique_items || Schema.has "contains" xs then
    fail Unsupported_combination path
      "Nonfinite positional uniqueness/matching is outside policy";
  List.iter
    (fun key ->
      if
        not
          (List.mem key
             ([
                "type";
                "$schema";
                "prefixItems";
                "items";
                "minItems";
                "maxItems";
                "uniqueItems";
                "minContains";
                "maxContains";
              ]
             @ annotations))
      then
        fail Construction_unavailable
          (path ^ "/" ^ key)
          "Positional assertion intersection pending")
    xs.keys;
  (match xs.dialect with
  | None
  | Some "https://json-schema.org/draft/2020-12/schema"
  | Some "https://json-schema.org/draft/2020-12/schema#" ->
      ()
  | _ ->
      fail Unsupported_dialect path
        "Positional constructor requires Draft 2020-12");
  let minimum = Option.value xs.min_items ~default:0
  and maximum = Option.value xs.max_items
      ~default:(let value = Option.value context.default_max_items ~default:max_int in
                if !Diagnostic.schema_preserving then max (max (Option.value xs.min_items ~default:0)
                  (if xs.contains = None then 0 else Option.value xs.min_contains ~default:1)) value else value) in
  if minimum > maximum then
    fail (if xs.max_items = None then No_instance_within_limits
          else Unsatisfiable_schema) path "Empty tuple length interval";
  if
    context.max_output_bytes < 2 || minimum > (context.max_output_bytes - 1) / 2
  then
    fail No_instance_within_limits path "Tuple minimum cannot fit output budget";
  let build at schema =
    try (Some (lower_schema context at schema), false) with
    | Failure_code (Unsatisfiable_schema, _, _) -> (None, false)
    | Failure_code ((No_instance_within_limits | Empty_within_generation_domain), _, _) -> (None, true)
  in
  let rec prefix count cost plans = function
    | _ when count = maximum -> (List.rev plans, cost, None, false)
    | [] -> (List.rev plans, cost, Some (), false)
    | child :: rest -> (
        let plan, limited =
          build (path ^ "/prefixItems/" ^ string_of_int count) child
        in
        match plan with
        | None -> (List.rev plans, cost, None, limited)
        | Some plan ->
            let next_cost =
              cost + plan.min_bytes + if count = 0 then 0 else 1
            in
            if next_cost > context.max_output_bytes then
              (List.rev plans, cost, None, true)
            else prefix (count + 1) next_cost (plan :: plans) rest)
  in
  let prefix, cost, tail_reachable, limited = prefix 0 2 [] xs.prefix_items in
  let count = List.length prefix in
  let tail, tail_limited =
    match tail_reachable with
    | None -> (None, false)
    | Some () ->
        build (path ^ "/items") (Option.value xs.items ~default:Schema.True)
  in
  let upper, budget_limited =
    match tail with
    | None -> (count, false)
    | Some tail ->
        let capacity =
          (context.max_output_bytes - cost + if count = 0 then 1 else 0)
          / (tail.min_bytes + 1)
        in
        let upper = min maximum (count + capacity) in
        (upper, upper < maximum)
  in
  if !Diagnostic.schema_preserving && budget_limited then
    fail Resource_profile_unavailable path "Tuple maximum exceeds the cost representation";
  if minimum > upper then
    empty_alternatives path
      (limited || tail_limited || budget_limited)
      "No tuple length fits the supported domains and limits";
  Plan.make
    (Plan.Tuple
       { prefix; tail; length_minimum = minimum; length_maximum = upper })

and lower_presence_formula context path xs (partition : Presence_formula.partition) =
  if List.exists (fun (_, disposition) -> disposition = Presence_formula.Forbidden) partition.cells then
    fail Unsupported_combination path "Presence exclusions coupled to a controller are outside the independent-branch policy";
  if xs.min_properties <> None || xs.max_properties <> None || xs.dependent_required <> None then
    fail Unsupported_combination path "Presence groups coupled to property counts or dependencies are outside policy";
  let base = Schema.without [ "allOf"; "anyOf"; "oneOf" ] { xs with applicators = [] } in
  (* A positive implication with disjoint ownership can reuse the component
     constructor, avoiding a product with an independent parent controller. *)
  let independent =
    if xs.condition = None || List.exists (fun (_, disposition) ->
        disposition = Presence_formula.Forbidden || disposition = Presence_formula.Impossible) partition.cells
    then None else
      let required_values = List.filter_map (function
          | Some value, Presence_formula.Required -> Some value | _ -> None) partition.cells in
      let absent_required = List.mem (None, Presence_formula.Required) partition.cells in
      let predicate = Schema.Assertions { Schema.empty with keys = [ "enum" ]; enum = Some required_values;
          source = obj [ ("enum", `List required_values) ] } in
      let guard = Schema.Assertions { Schema.empty with keys = [ "properties"; "required" ];
          properties = [ partition.controller, predicate ];
          required = (if absent_required then [] else [partition.controller]) } in
      let consequence = Schema.Assertions { Schema.empty with keys = [ "required" ]; required = [partition.member] } in
      let component = Schema.Assertions { Schema.empty with keys = [ "if"; "then" ];
          condition = Some guard; consequent = Some consequence } in
      let original = Schema.Assertions { Schema.empty with keys = [ "if"; "then"; "else" ];
          condition = xs.condition; consequent = xs.consequent; alternative = xs.alternative } in
      let parent = Schema.with_keys [ "allOf" ] (Schema.without [ "if"; "then"; "else" ]
          { base with condition = None; consequent = None; alternative = None;
                      applicators = [Schema.All_of, [original; component]] }) in
      Independent_conditionals.partition parent
  in
  match independent with
  | Some parts -> Plan.make (Plan.Object_merge (List.map (fun (part : Independent_conditionals.component) ->
      { Plan.owned_keys = part.names; open_keys = part.open_keys;
        body = lower_schema context path (Normalize.schema part.schema) }) parts))
  | None ->
      if xs.condition <> None then
        fail Unsupported_combination path "Presence rule overlaps another conditional component";
      let branches, _, limited = collect_alternatives partition.cells (fun (choice, disposition) ->
          if disposition = Presence_formula.Impossible then None else
          let controller_schema = match choice with None -> Schema.False | Some value -> Schema.literal value in
          let properties = (partition.controller, controller_schema) :: List.remove_assoc partition.controller base.properties in
          let properties = if disposition = Presence_formula.Forbidden then
              (partition.member, Schema.False) :: List.remove_assoc partition.member properties else properties in
          let required = List.sort_uniq String.compare (base.required
              @ (if Option.is_some choice then [partition.controller] else [])
              @ (if disposition = Presence_formula.Required then [partition.member] else [])) in
          let residual = Schema.Assertions (Schema.with_keys [ "properties"; "required" ]
              {base with properties; required}) in
          let predicate = obj [ ("type", `String "object");
              ("properties", obj [partition.controller, (match choice with None -> `Bool false | Some value -> obj ["const", value])]);
              ("required", `List (if Option.is_some choice then [`String partition.controller] else [])) ] in
          Some { Plan.option_value = obj ["schema_json", `String (Json.to_string predicate)];
                 alternative = lower_schema context path residual }) in
      if branches = [] then empty_alternatives path limited "No feasible local presence partition";
      Plan.make (Plan.Union (nonempty path branches))

and lower_presence context path xs (kind, names) =
  if xs.dependent_required <> None || xs.condition <> None || xs.negated <> None
     || xs.min_properties <> None || xs.max_properties <> None
  then
    fail Unsupported_combination path
      "Presence alternatives combined with dependencies, conditionals, exclusions or \
       property counts are outside policy";
  let base =
    Schema.without [ Schema.applicator_name kind ] { xs with applicators = [] }
  in
  let unique_names = List.sort_uniq compare names in
  let live, _, limited =
    collect_alternatives unique_names (fun selected ->
        if
          kind = Schema.One_of
          && List.length (List.filter (( = ) selected) names) <> 1
        then None
        else
          let forbidden =
            if kind = Schema.One_of then
              List.concat (List.filter (( <> ) selected) unique_names)
            else []
          in
          let properties =
            List.filter
              (fun (name, _) -> not (List.mem name forbidden))
              base.properties
            @ List.map (fun name -> (name, Schema.False)) forbidden
          in
          let residual =
            Schema.Assertions
              (Schema.with_keys
                 [ "properties"; "required" ]
                 {
                   base with
                   properties;
                   required =
                     List.sort_uniq String.compare (selected @ base.required);
                 })
          in
          let predicate =
            obj
              [
                ("type", `String "object");
                ("required", `List (List.map (fun key -> `String key) selected));
                ( "properties",
                  obj (List.map (fun name -> (name, `Bool false)) forbidden) );
              ]
          in
          Some
            {
              Plan.option_value =
                obj [ ("schema_json", `String (Json.to_string predicate)) ];
              alternative = lower_schema context path residual;
            })
  in
  if live = [] then
    empty_alternatives path limited "No feasible presence alternative";
  Plan.make (Plan.Union (nonempty path live))

and lower_applicator context path xs =
  (match xs.dialect with
  | None
  | Some "https://json-schema.org/draft/2020-12/schema"
  | Some "https://json-schema.org/draft/2020-12/schema#" -> ()
  | _ -> fail Unsupported_dialect path "Applicator requires a supported dialect");
  let kind, schemas =
    match xs.applicators with
    | [ pair ] -> pair
    | _ ->
        fail Unsupported_combination path
          "Interacting applicators are outside the initial policy"
  in
  let keyword = Schema.applicator_name kind in
  let object_parent =
    kind <> Schema.All_of && xs.types = Some (Schema.Single Schema.Object)
  in
  let inherited = if object_parent then [ "type"; "required" ] else [] in
  if List.exists
       (fun k ->
         k <> keyword && k <> "$schema"
         && not (k = "additionalProperties" && xs.additional_properties = Some Schema.True)
         && not (List.mem k (inherited @ annotations)))
       xs.keys
  then
    fail Construction_unavailable path "Applicator sibling intersection pending";
  if schemas = [] then
    fail Invalid_schema
      (path ^ "/" ^ keyword)
      "Applicator requires a nonempty schema array";
  let schemas =
    if object_parent then
      List.map
        (fun schema ->
          Normalize.schema (Object_alternatives.inherit_requirements xs schema))
        schemas
    else schemas
  in
  let rec pairwise_disjoint = function
    | [] -> true
    | first :: rest ->
        List.for_all (Object_alternatives.disjoint first) rest
        && pairwise_disjoint rest
  in
  let separated = kind <> Schema.All_of && pairwise_disjoint schemas in
  let live, unsatisfiable, limited =
    collect_alternatives
      (List.mapi (fun i schema -> (i, schema)) schemas)
      (fun (i, schema) ->
        let at = path ^ "/" ^ keyword ^ "/" ^ string_of_int i in
        (match schema with
        | Schema.Assertions fields
          when Option.is_some (Finite_literal.candidates fields) -> ()
        | Schema.Assertions { applicators = [ (Schema.All_of, _) ]; _ }
          when kind = Schema.All_of ->
            fail Construction_unavailable at
              "Nested deterministic conjunction requires an unimplemented intersection"
        | Schema.Assertions { applicators = _ :: _; _ } when not separated ->
            fail Unsupported_combination at
              "Same-instance applicator composition is outside the initial \
               policy"
        | _ -> ());
        Some (schema, lower_schema context at schema))
  in
  if kind = Schema.All_of && unsatisfiable then
    fail Unsatisfiable_schema path "Conjunct has no satisfying value";
  if live = [] || (kind = Schema.All_of && limited) then
    empty_alternatives path limited "Applicator has no value within limits";
  if List.for_all (fun (_, p) -> is_finite p) live then (
    let domains = List.map (fun (_, p) -> finite_values path p) live in
    let values =
      List.concat domains |> List.sort_uniq compare
      |> List.filter (fun value ->
          let count = List.length (List.filter (List.mem value) domains) in
          match kind with
          | Schema.One_of -> count = 1
          | Schema.All_of -> count = List.length domains
          | Schema.Any_of -> count > 0)
    in
    if values = [] then
      fail Unsatisfiable_schema path "Empty finite applicator domain";
    finite path values)
  else if
    List.for_all
      (fun (_, plan) -> Option.is_some (literal_domain path plan))
      live
  then (
    let domains =
      List.map (fun (_, plan) -> Option.get (literal_domain path plan)) live
    in
    let values =
      List.concat domains
      |> List.sort_uniq (fun a b ->
          String.compare (Literal_value.wire a) (Literal_value.wire b))
      |> List.filter (fun value ->
          let count =
            List.length
              (List.filter (List.exists (Literal_value.equal value)) domains)
          in
          match kind with
          | Schema.One_of -> count = 1
          | Schema.All_of -> count = List.length domains
          | Schema.Any_of -> count > 0)
    in
    if values = [] then
      fail Unsatisfiable_schema path "Empty finite applicator domain";
    Plan.make (Plan.Literal_choices (nonempty path values)))
  else if kind = Schema.All_of then
    match live with
    | [ (_, plan) ] -> plan
    | _ ->
        fail Construction_unavailable path "Nonfinite conjunction merge pending"
  else (
    (if kind = Schema.One_of then
       let schemas = List.map fst live in
       List.iteri
         (fun i a ->
           List.iteri
             (fun j b ->
               if i < j && not (Object_alternatives.disjoint a b) then
                 fail Unsupported_combination path
                   "oneOf branches lack a proved type, required-tag or closed-key partition")
             schemas)
         schemas);
    let branches =
      List.map
        (fun (schema, plan) ->
          {
            Plan.option_value =
              obj
                [
                  ( "schema_json",
                    `String (Json.to_string (Schema.source schema)) );
                ];
            alternative = plan;
          })
        live
    in
    Plan.make (Plan.Union (nonempty path branches)))

and lower_union context path xs =
  let types =
    match xs.types with Some (Schema.Union types) -> types | _ -> assert false
  in
  let branches, _, limited =
    collect_alternatives types (fun typ ->
        let residual =
          Schema.Assertions { xs with types = Some (Schema.Single typ) }
        in
        Some
          {
            Plan.option_value =
              obj [ ("type", `String (Schema.primitive_name typ)) ];
            alternative = lower_schema context path (Normalize.schema residual);
          })
  in
  if branches = [] then
    empty_alternatives path limited "Empty type union within limits";
  if
    List.for_all
      (fun (branch : Plan.branch) -> is_finite branch.alternative)
      branches
  then
    List.concat_map
      (fun (branch : Plan.branch) -> finite_values path branch.alternative)
      branches
    |> List.sort_uniq compare |> finite path
  else Plan.make (Plan.Union (nonempty path branches))

and lower_regular_intersection context path parts =
  let minimum = List.fold_left (fun n fields ->
      max n (Option.value fields.Schema.min_length ~default:0)) 0 parts in
  let maximum = List.fold_left (fun n fields ->
      min n (Option.value fields.Schema.max_length ~default:max_int)) max_int parts in
  if minimum > maximum then
    fail Unsatisfiable_schema path "Empty intersected string length interval";
  if minimum > context.max_output_bytes then
    fail No_instance_within_limits path "Minimum string exceeds maximum supported byte budget";
  let patterns = List.filter_map (fun fields -> fields.Schema.pattern) parts
      |> List.sort_uniq String.compare in
  match patterns with
  | [] -> Plan.make (Plan.String_value (bounds minimum maximum))
  | first :: rest ->
      (try
         let domain pattern = string_domain context pattern minimum
             (if maximum = max_int then None else Some maximum) in
         let language = List.fold_left (fun language pattern ->
             match fst (Regular_language.partition language (domain pattern).automaton) with
             | Some matching -> matching
             | None -> raise Regular_language.Empty) (domain first) rest in
         Plan.make (Plan.Regular_string language)
       with
       | Regular_language.Empty ->
           fail Unsatisfiable_schema path "Empty regular string intersection"
       | Regular_language.Invalid message -> fail Invalid_schema path message
       | Regular_language.Unsupported message -> fail Construction_unavailable path message)

and lower_conditional context path xs =
  match xs.condition with
  | Some (Schema.True | Schema.False as guard) ->
      let base = Schema.Assertions (Schema.without [ "if"; "then"; "else" ]
          { xs with condition = None; consequent = None; alternative = None }) in
      let consequence = Option.value
          (if guard = Schema.True then xs.consequent else xs.alternative) ~default:Schema.True in
      (match Intersection.deterministic base consequence with
       | Some schema -> lower_schema context path (Normalize.schema schema)
       | None -> fail Construction_unavailable path "Constant conditional intersection pending")
  | _ -> lower_controlled_conditional context path xs

and lower_controlled_conditional context path xs =
  let unavailable message = fail Construction_unavailable path message in
  let base =
    Schema.without [ "if"; "then"; "else" ]
      { xs with condition = None; consequent = None; alternative = None }
  in
  if base.types <> Some (Schema.Single Schema.Object) then
    unavailable "Conditional requires an object";
  let guard = Schema.assertions (path ^ "/if") (Option.get xs.condition) in
  if
    List.exists
      (fun k -> not (List.mem k ([ "properties"; "required"; "type" ] @ annotations)))
      guard.keys
  then unavailable "Guard shape pending";
  (match guard.types with
   | None | Some (Schema.Single Schema.Object) -> ()
   | _ -> unavailable "Guard type requires object specialization");
  let controller, predicate =
    match guard.properties, guard.required with
    | [ pair ], _ -> pair
    | [], [ controller ] -> (controller, Schema.True)
    | _ -> unavailable "Expected one controller"
  in
  let rec check_predicate = function
    | Schema.True | Schema.False -> ()
    | Schema.Reference _ -> unavailable "Recursive controller predicate pending"
    | Schema.Assertions predicate ->
        if List.exists (fun key -> not (List.mem key
            ([ "type"; "const"; "enum"; "minimum"; "maximum";
               "exclusiveMinimum"; "exclusiveMaximum"; "multipleOf";
               "minLength"; "maxLength"; "pattern"; "not" ] @ annotations))) predicate.keys
        then unavailable "Controller predicate must contain local scalar assertions";
        Option.iter check_predicate predicate.negated
  in
  check_predicate predicate;
  let required = base.required in
  let optional = not (List.mem controller required) in
  if List.exists (( <> ) controller) guard.required then
    unavailable "Other guard requirements pending";
  let source =
    match List.assoc_opt controller base.properties with
    | Some value -> value
    | None -> unavailable "Undeclared controller pending"
  in
  let values, complement, controller_limited =
    try
      (* Retain whether the profile removed a controller alternative, so an
         empty continuation set is not misreported as schema unsatisfiability. *)
      let without_numeric_profile =
        {
          context with
          numeric_profile = None;
          numeric_domains = create_numeric_domain_cache ();
        }
      in
      let plan =
        lower_schema without_numeric_profile
          (path ^ "/properties/" ^ escape controller)
          source
      in
      match literal_domain path plan with
      | None ->
          let literals = match predicate with
            | Schema.Assertions p when List.for_all (fun key ->
                List.mem key ([ "const"; "enum" ] @ annotations)) p.keys ->
                (match p.const, p.enum with
                 | Some value, None -> [ value ]
                 | None, Some values -> values
                 | _ -> unavailable "Infinite controller needs a literal or enum guard")
            | _ -> unavailable "Infinite controller needs a literal or enum guard" in
          if not (List.for_all (function `String _ -> true | _ -> false) literals) then
            unavailable "Infinite controller partition requires string literals";
          let source_fields = match source with
            | Schema.Assertions fields when fields.types = Some (Schema.Single Schema.String)
                && fields.negated = None -> fields
            | _ -> unavailable "Infinite controller partition requires an independent string domain" in
          let nested = function Some (Schema.Assertions fields) -> fields.condition <> None | _ -> false in
          if nested xs.consequent || nested xs.alternative then
            unavailable "Nested infinite-controller partitions are not yet constructed";
          let literals = List.sort_uniq compare literals |> List.filter (fun value ->
              try ignore (Finite_literal.compile path source [ value ]); true with
              | Failure_code (Unsatisfiable_schema, _, _) -> false) in
          let excluded = Schema.Assertions
              { Schema.empty with keys = [ "enum" ]; enum = Some literals;
                source = obj [ ("enum", `List literals) ] } in
          let complement = Schema.Assertions (Schema.with_keys [ "not" ]
              { source_fields with negated = Some excluded;
                source = obj [ ("allOf", `List [ Schema.source source;
                    obj [ ("not", Schema.source excluded) ] ]) ] }) in
          (literals, Some complement, false)
      | Some values ->
          List.iter
            (function
              | Literal_value.Array _ | Literal_value.Object _ ->
                  unavailable "Controller must be scalar"
              | _ -> ())
            values;
          let bounded =
            match context.numeric_profile with
            | None -> values
            | Some profile ->
                List.filter (Literal_value.within_profile profile) values
          in
          let limited = List.length bounded <> List.length values in
          if bounded = [] && limited && not optional then
            fail No_instance_within_limits path
              "Controller exceeds numeric profile";
          ( List.map
              (fun value -> Json.from_string (Literal_value.wire value))
              bounded,
            None, limited )
    with
    | Failure_code (Unsatisfiable_schema, _, _) when optional -> ([], None, false)
    | Failure_code (No_instance_within_limits, _, _) when optional -> ([], None, true)
  in
  let matches predicate value =
    try
      ignore (Finite_literal.compile
          (path ^ "/if/properties/" ^ escape controller) predicate [ value ]);
      true
    with Failure_code (Unsatisfiable_schema, _, _) -> false
  in
  let absent_matches = not (List.mem controller guard.required) in
  let choices =
    (if optional then [ Missing ] else []) @ List.map (fun value -> Known value) values
    @ (match complement with None -> [] | Some schema -> [ Other_strings schema ])
  in
  let matches_choice = function
    | Missing -> absent_matches
    | Known value -> matches predicate value
    | Other_strings _ -> false in
  let yes_choices, no_choices = List.partition matches_choice choices in
  let consequence choices = function
    | Some (Schema.Reference _) ->
        unavailable "Recursive conditional consequences pending"
    | None | Some Schema.True -> Some Schema.True
    | Some Schema.False -> None
    | Some (Schema.Assertions branch) ->
        (* This consequence is evaluated only on the parent object. A single
           forbidden field is therefore an exact local property assertion. *)
        let branch = match branch.negated with
          | Some (Schema.Assertions excluded)
            when List.for_all (fun key -> key = "required" || List.mem key annotations)
                   excluded.keys -> (
              match excluded.required with
              | [ name ] ->
                  Schema.with_keys [ "properties" ]
                    (Schema.without [ "not" ]
                       { branch with negated = None;
                         properties = (name, Schema.False) ::
                           List.remove_assoc name branch.properties })
              | _ -> branch)
          | _ -> branch
        in
        let all_present = choices <> [] && List.for_all ((<>) Missing) choices in
        let controller_constraint = List.assoc_opt controller branch.properties in
        let redundant_property = match controller_constraint with
          | None -> true
          | Some assertion when assertion = source || assertion = Schema.True -> true
          | Some assertion ->
              check_predicate assertion;
              choices <> [] && List.for_all (function
                  | Missing -> true
                  | Known value -> matches assertion value
                  | Other_strings _ -> false) choices in
        if not redundant_property || (List.mem controller branch.required && not all_present) then
          fail Unsupported_combination path
            "Conditional consequence can invalidate its chosen controller";
        (* A controller assertion proved true in this arm adds no information.
           Removing it preserves the original domain rather than rewriting the
           model's already-selected value. No SAT or witness search is involved. *)
        let branch = { branch with properties = List.remove_assoc controller branch.properties;
                                   required = List.filter ((<>) controller) branch.required } in
        let group_mentions_controller = positive_presence_group branch &&
            (match presence_alternatives { branch with types = Some (Schema.Single Schema.Object) } with
             | Some (_, names) -> List.exists (List.mem controller) names | None -> false) in
        let branch = if group_mentions_controller then (
            if not all_present then fail Unsupported_combination path
                "Presence group can constrain its chosen controller";
            Schema.without [ "anyOf" ] { branch with applicators = [] }) else branch in
        if (branch.applicators <> [] && not (positive_presence_group branch))
           || Option.is_some branch.condition then
          fail Unsupported_combination path
            "Composed conditional consequences are outside the initial policy";
        Some (Schema.Assertions branch)
  in
  let prepare choices = Conditional_tree.prepare ~controller ~path ~check_predicate
      ~leaf:(consequence choices) in
  let yes = prepare yes_choices xs.consequent and no = prepare no_choices xs.alternative in
  let branches, _, limited =
    collect_alternatives choices (fun choice ->
        let matched =
          match choice with
          | Missing -> absent_matches
          | Known value -> matches predicate value
          | Other_strings _ -> false
        in
        let selected = match choice with
          | Missing -> Conditional_tree.select ~path ~matches None (if matched then yes else no)
          | Known value -> Conditional_tree.select ~path ~matches (Some value) (if matched then yes else no)
          | Other_strings _ -> consequence no_choices xs.alternative in
        match selected with
        | None -> None
        | Some consequence ->
            let properties =
              List.map
                (fun (key, schema) ->
                  ( key,
                    if key = controller then
                      match choice with
                      | Missing -> Schema.False
                      | Known value -> Schema.literal value
                      | Other_strings schema -> schema
                    else schema ))
                base.properties
            in
            let required =
              List.sort_uniq String.compare
                (required
                @ match choice with Missing -> [] | Known _ | Other_strings _ -> [ controller ])
            in
            let residual =
              Schema.Assertions
                (Schema.with_keys
                   [ "properties"; "required" ]
                   { base with properties; required })
            in
            let intersection = match residual with
              | Schema.Assertions fields when Option.is_some (presence_alternatives fields) ->
                  (* Preserve the presence constructor: distributing a oneOf
                     into full records would lose its exact exclusion rules. *)
                  let kind, _ = List.hd fields.applicators in
                  let keyword = Schema.applicator_name kind in
                  let common = Schema.Assertions (Schema.without [ keyword ]
                      { fields with applicators = [] }) in
                  Option.map (function
                    | Schema.Assertions merged -> Schema.Assertions
                        (Schema.with_keys [ keyword ]
                           { merged with applicators = fields.applicators;
                             source = obj [ ("allOf", `List [ Schema.source residual;
                                                            Schema.source consequence ]) ] })
                    | other -> other)
                    (Intersection.deterministic common consequence)
              | _ -> (match consequence with
                  | Schema.Assertions fields when positive_presence_group fields ->
                      if base.applicators <> [] then
                        fail Unsupported_combination path "Interacting presence groups are outside policy";
                      let common = Schema.Assertions (Schema.without [ "anyOf" ]
                          { fields with applicators = [] }) in
                      Option.map (function
                        | Schema.Assertions merged -> Schema.Assertions
                            (Schema.with_keys [ "anyOf" ]
                               { merged with applicators = fields.applicators;
                                 source = obj [ ("allOf", `List [ Schema.source residual;
                                                                Schema.source consequence ]) ] })
                        | other -> other)
                        (Intersection.deterministic residual common)
                  | _ -> Intersection.deterministic residual consequence) in
            let residual =
              match intersection with
              | Some schema -> Normalize.schema schema
              | None -> unavailable "Conditional consequence intersection constructor pending"
            in
            let continuation = lower_schema context path residual in
            let continuation = match choice with
              | Missing -> continuation
              | Known _ | Other_strings _ -> Controller_order.apply controller continuation in
            Some (choice, continuation))
  in
  if branches = [] then
    empty_alternatives path
      (limited || controller_limited)
      "No feasible conditional branch within limits";
  match complement with
  | None ->
      let branches = List.map (fun (choice, continuation) ->
          let option, value = match choice with
            | Missing -> obj [ ("present", `Bool false) ], None
            | Known value ->
                (if optional then obj [ ("present", `Bool true); ("value", value) ] else value),
                Some (Literal_value.of_json path value)
            | Other_strings _ -> assert false in
          { Plan.choice = option; value; continuation }) branches in
      Plan.make (Plan.Dispatch { controller; branches = nonempty path branches })
  | Some _ ->
      let branches = List.map (fun (choice, alternative) ->
          let predicate = match choice with
            | Missing -> obj [ ("type", `String "object");
                ("properties", obj [ (controller, `Bool false) ]) ]
            | Known value -> obj [ ("type", `String "object");
                ("required", `List [ `String controller ]);
                ("properties", obj [ (controller, obj [ ("const", value) ]) ]) ]
            | Other_strings schema -> obj [ ("type", `String "object");
                ("required", `List [ `String controller ]);
                ("properties", obj [ (controller, Schema.source schema) ]) ] in
          { Plan.option_value = obj [ ("schema_json", `String (Json.to_string predicate)) ];
            alternative }) branches in
      Plan.make (Plan.Union (nonempty path branches))

let compile ?numeric_profile ?numeric_domains ?string_domains
    ?default_max_value_bytes ?default_max_items ?default_max_properties ?default_max_key_bytes ?(integer_wire = Numeric_language.Mathematical)
    ?(reference = fun path _ ->
      fail Construction_unavailable path "Reference procedure unavailable")
    ~max_output_bytes path schema =
  lower_schema
    {
      max_output_bytes; default_max_value_bytes; default_max_items; default_max_properties; default_max_key_bytes;
      numeric_profile; reference; integer_wire;
      numeric_domains = (match numeric_domains with
        | Some cache -> cache | None -> create_numeric_domain_cache ());
      string_domains = (match string_domains with
        | Some cache -> cache | None -> create_string_domain_cache ());
    }
    path schema
