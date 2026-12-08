(** Typed generator IR. Minimum byte costs are derived by [make]. *)
module Scalar : sig
  type t = Null | Boolean of bool | String of string

  val to_json : t -> Json.t
  val of_json : Json.t -> t option
  val bytes : t -> int
end

module Nonempty : sig
  type 'a t

  val of_list : 'a list -> 'a t option
  val to_list : 'a t -> 'a list
  val map : ('a -> 'b) -> 'a t -> 'b t
  val minimum : ('a -> int) -> 'a t -> int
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

type t = private { node : node; min_bytes : int }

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

val minimum_bytes : t -> int
val make : node -> t

val uses_unconstrained_json : t -> bool
(** True when an unrestricted value or an open object's extra value can execute.
*)
