exception Unsupported of string
exception Empty

type integer_wire = Mathematical | Digits_only

type compiled = private {
  integer : bool;
  integer_wire : integer_wire;
  constraints_json : string;
  constraints : Numeric_constraints.t;
  excluded : Decimal.t list;
  automaton : Regular_language.dfa;
  min_bytes : int;
  max_bytes : int option;
}

val compile :
  ?integer_wire:integer_wire ->
  ?profile:Numeric_profile.t ->
  integer:bool ->
  Numeric_constraints.t ->
  compiled

val compile_canonical :
  profile:Numeric_profile.t -> integer:bool -> Numeric_constraints.t -> compiled
(** One shortest supported wire per exact value, for semantic uniqueness. *)


val exclude : ?profile:Numeric_profile.t -> compiled -> Decimal.t list -> compiled
(** Exact finite semantic subtraction, including all supported wire spellings.
    Retains exclusions for subsequent canonical-value construction. *)

val partition : compiled -> compiled -> compiled option * compiled option
(** Intersection and difference within the left numeric representation. *)
