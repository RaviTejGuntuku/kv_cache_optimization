(** A finite graph of schema evaluation locations, before reference expansion.
    This is structural analysis, not a satisfiability certificate. *)
type step = Same_instance | Child_instance

type edge = { target : string; step : step }

type node = {
  location : string;
  source : Json.t;
  reference : string option;
  edges : edge list;
}

type component = { locations : string list; recursive : bool }
type t

val build :
  ?tuple_items:bool ->
  legacy:bool ->
  check:(string -> Json.t -> unit) ->
  resolve:(string -> string -> string * Json.t) ->
  Json.t ->
  t

val nodes : t -> node list
val components : t -> component list

val zero_progress_cycles : t -> string list list
(** Cycles remaining after removing child-instance edges. *)
