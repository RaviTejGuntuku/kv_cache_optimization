(** Decoded schema AST. Only instance values and prompt descriptions retain
    JSON. *)
type primitive = Null | Boolean | String | Number | Integer | Array | Object

type types = Single of primitive | Union of primitive list
type applicator = Any_of | One_of | All_of

type t = True | False | Reference of string | Assertions of assertions

and assertions = {
  keys : string list;
  source : Json.t;
  types : types option;
  numeric : Numeric_constraints.t;
  enum : Json.t list option;
  const : Json.t option;
  dialect : string option;
  min_length : int option;
  max_length : int option;
  pattern : string option;
  min_items : int option;
  max_items : int option;
  min_contains : int option;
  max_contains : int option;
  unique_items : bool;
  items : t option;
  prefix_items : t list;
  contains : t option;
  unevaluated_items : t option;
  properties : (string * t) list;
  pattern_properties : (string * t) list;
  required : string list;
  min_properties : int option;
  max_properties : int option;
  property_names : t option;
  additional_properties : t option;
  unevaluated_properties : t option;
  dependent_required : (string * string list) list option;
  applicators : (applicator * t list) list;
  negated : t option;
  condition : t option;
  consequent : t option;
  alternative : t option;
}

val empty : assertions
val primitive_name : primitive -> string
val applicator_name : applicator -> string
val has : string -> assertions -> bool
val without : string list -> assertions -> assertions
val with_keys : string list -> assertions -> assertions
val assertions : string -> t -> assertions
val literal : Json.t -> t

val decode :
  ?reference:(string -> t) -> ?legacy_refs:bool -> string -> Json.t -> t

val source : t -> Json.t
