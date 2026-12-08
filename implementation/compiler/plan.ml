let ( + ) = Checked_size.add
let ( * ) = Checked_size.mul

(** Typed generator IR. JSON is a serialization format, never an operation tag.
*)
module Scalar = struct
  type t = Null | Boolean of bool | String of string

  let to_json = function
    | Null -> `Null
    | Boolean value -> `Bool value
    | String value -> `String value

  let of_json = function
    | `Null -> Some Null
    | `Bool value -> Some (Boolean value)
    | `String value -> Some (String value)
    | `Assoc _ | `List _ | `Int_array _ | `Int _ | `Number _ -> None

  let bytes value =
    String.length
      (match value with
      | String text -> Json.canonical_string text
      | _ -> Json.to_string (to_json value))
end

module Nonempty = struct
  type 'a t = { first : 'a; rest : 'a list }

  let of_list = function [] -> None | first :: rest -> Some { first; rest }
  let to_list { first; rest } = first :: rest
  let map f { first; rest } = { first = f first; rest = List.map f rest }

  let minimum f { first; rest } =
    List.fold_left (fun n value -> min n (f value)) (f first) rest
end

type bounds = { lower : int; upper : int option }
type number_kind = Integer | Number
type canonical_shape = Numeric of bool | Text | Record | Other

type canonical_domain = {
  wire_language : Regular_language.dfa;
  wire_minimum : int;
  wire_maximum : int;
  shape : canonical_shape;
  contains_array : bool;
  field_names : string list;
  schema_json : string;
}

type distinct_array = {
  item : canonical_domain;
  capacity : Finite_capacity.t;
  cost_by_count : int list;
  min_items : int;
  max_items : int;
}

type distinct_matching = {
  matching_domain : distinct_array option;
  other_domain : distinct_array option;
  matching_predicate : Json.t;
  matching_minimum : int;
  matching_maximum : int;
  count_costs : int list;
  count_minimum : int;
  count_maximum : int;
}

type t = { node : node; min_bytes : int }

and node =
  | Call of t
  | Dictionary of dictionary_plan
  | Any_json
  | Literal_choices of Literal_value.t Nonempty.t
  | Integer_choices of Z.t Nonempty.t
  | Finite of Scalar.t Nonempty.t
  | Number_value of number_kind
  | Numeric_value of Numeric_language.compiled
  | String_value of bounds
  | Regular_string of Regular_language.compiled
  | Array of array_plan
  | Tuple of tuple_plan
  | Unique_array of unique_array
  | Distinct_array of distinct_array
  | Distinct_matching of distinct_matching
  | Matching_array of matching_array
  | Partitioned_array of partitioned_array
  | Object of object_plan
  | Object_merge of object_component list
  | Counted_object of counted_object
  | Union of branch Nonempty.t
  | Dispatch of dispatch

and dictionary_plan = {
  domains : dictionary_domain list;
  required_keys : (string * int) list;
  property_counts : dictionary_counts option;
}

and dictionary_counts = {
  minimum_keys : int;
  maximum_keys : int;
  saturation : int;
  capacities : Finite_capacity.t list;
  minimum_bytes : int;
}

and dictionary_domain = {
  key_language : Regular_language.compiled;
  key_schema_json : string;
  value_plan : t;
  value_schema_json : string;
}

and array_plan = { item_count : bounds; item : t option }

and tuple_plan = {
  prefix : t list;
  tail : t option;
  length_minimum : int;
  length_maximum : int;
}

and unique_array = {
  values : Scalar.t list;
  matching : bool list;
  min_contains : int;
  max_contains : int;
  cost_by_count : int list;
  min_items : int;
  max_items : int;
}

and matching_array = {
  domain : Scalar.t list;
  matches : bool list;
  match_count : bounds;
  length : bounds;
  minimum_cost : int;
}

and matching_target = Item_value | Required_field of string

and partitioned_array = {
  matching_item : t option;
  other_item : t option;
  matching_values : Json.t list;
  matching_schema : Json.t option;
  matching_target : matching_target;
  match_bounds : bounds;
  length_bounds : bounds;
  partition_minimum_cost : int;
}

and slot = {
  name : string;
  required : bool;
  plan : t;
  requires : int list option;
}

and object_plan = {
  slots : slot list;
  additional : additional_properties;
  declared_keys : string list;
}

and object_component = { owned_keys : string list; open_keys : bool; body : t }

and counted_object = {
  record : object_plan;
  minimum_properties : int;
  maximum_properties : int;
  completion_costs : int list list;
}

and additional_properties = Closed | Open of t
and branch = { option_value : Json.t; alternative : t }

and dispatch_branch = {
  choice : Json.t;
  value : Literal_value.t option;
  continuation : t;
}

and dispatch = { controller : string; branches : dispatch_branch Nonempty.t }

let key_bytes name = String.length (Json.canonical_string name)
let minimum_bytes plan = plan.min_bytes

let make node =
  let min_bytes =
    match node with
    | Call body -> body.min_bytes
    | Dictionary { property_counts = Some counts; _ } -> counts.minimum_bytes
    | Dictionary dictionary ->
        2 + max 0 (List.length dictionary.required_keys - 1)
        + List.fold_left (fun sum (name, index) ->
            sum + key_bytes name + 1 + (List.nth dictionary.domains index).value_plan.min_bytes)
            0 dictionary.required_keys
    | Any_json | Number_value _ -> 1
    | Integer_choices values -> Nonempty.minimum (fun value -> String.length (Z.to_string value)) values
    | Literal_choices values ->
        Nonempty.minimum
          (fun value -> String.length (Literal_value.wire value))
          values
    | Finite values -> Nonempty.minimum Scalar.bytes values
    | String_value { lower; _ } -> lower + 2
    | Regular_string regular -> regular.min_bytes
    | Numeric_value numeric -> numeric.min_bytes
    | Array { item = None; _ } -> 2
    | Array { item_count = { lower = 0; _ }; _ } -> 2
    | Array { item_count = { lower; _ }; item = Some item } ->
        1 + (lower * (item.min_bytes + 1))
    | Tuple tuple ->
        let needed = ref tuple.length_minimum in
        let cost =
          List.fold_left
            (fun cost item ->
              if !needed = 0 then cost
              else (
                decr needed;
                cost + item.min_bytes))
            0 tuple.prefix
        in
        let cost =
          cost
          +
          if !needed = 0 then 0 else !needed * (Option.get tuple.tail).min_bytes
        in
        2 + max 0 (tuple.length_minimum - 1) + cost
    | Unique_array array -> List.nth array.cost_by_count array.min_items
    | Distinct_array array -> List.nth array.cost_by_count array.min_items
    | Distinct_matching array -> List.nth array.count_costs array.count_minimum
    | Matching_array array -> array.minimum_cost
    | Partitioned_array array -> array.partition_minimum_cost
    | Counted_object counted -> 2 + List.hd (List.hd counted.completion_costs)
    | Object_merge parts ->
        let nonempty = List.filter (fun part -> part.body.min_bytes > 2) parts in
        2 + max 0 (List.length nonempty - 1)
        + List.fold_left (fun cost part -> cost + part.body.min_bytes - 2) 0 nonempty
    | Object { slots; _ } ->
        let required = List.filter (fun (slot : slot) -> slot.required) slots in
        2
        + max 0 (List.length required - 1)
        + List.fold_left
            (fun bytes (slot : slot) ->
              bytes + key_bytes slot.name + 1 + slot.plan.min_bytes)
            0 required
    | Union branches ->
        Nonempty.minimum
          (fun (branch : branch) -> branch.alternative.min_bytes)
          branches
    | Dispatch { branches; _ } ->
        Nonempty.minimum
          (fun (branch : dispatch_branch) -> branch.continuation.min_bytes)
          branches
  in
  { node; min_bytes }

(** Whether execution can reach the parametric JSON constructor, including
    values of dynamically named additional properties. *)
module Identity = Hashtbl.Make (struct
  type nonrec t = t

  let equal a b = a == b
  let hash = Hashtbl.hash
end)

let uses_unconstrained_json root =
  let memo = Identity.create 32 in
  let rec uses_unconstrained_json plan =
    match Identity.find_opt memo plan with
    | Some answer -> answer
    | None ->
        let answer = compute plan in
        Identity.add memo plan answer;
        answer
  and compute plan =
    match plan.node with
    | Call body -> uses_unconstrained_json body
    | Dictionary dictionary ->
        List.exists
          (fun domain -> uses_unconstrained_json domain.value_plan)
          dictionary.domains
    | Any_json -> true
    | Object_merge parts -> List.exists (fun part -> uses_unconstrained_json part.body) parts
    | Object object_plan | Counted_object { record = object_plan; _ } ->
        (match object_plan.additional with
          | Closed -> false
          | Open value -> uses_unconstrained_json value)
        || List.exists
             (fun (slot : slot) -> uses_unconstrained_json slot.plan)
             object_plan.slots
    | Tuple { prefix; tail; _ } ->
        List.exists uses_unconstrained_json prefix
        || Option.fold ~none:false ~some:uses_unconstrained_json tail
    | Array { item; _ } ->
        Option.fold ~none:false ~some:uses_unconstrained_json item
    | Partitioned_array array ->
        Option.fold ~none:false ~some:uses_unconstrained_json
          array.matching_item
        || Option.fold ~none:false ~some:uses_unconstrained_json
             array.other_item
    | Union branches ->
        List.exists
          (fun (branch : branch) -> uses_unconstrained_json branch.alternative)
          (Nonempty.to_list branches)
    | Dispatch { branches; _ } ->
        List.exists
          (fun (branch : dispatch_branch) ->
            uses_unconstrained_json branch.continuation)
          (Nonempty.to_list branches)
    | Integer_choices _ | Literal_choices _ | Finite _ | Number_value _ | Numeric_value _
    | String_value _ | Regular_string _ | Unique_array _ | Distinct_array _
    | Matching_array _ | Distinct_matching _ ->
        false
  in
  uses_unconstrained_json root
