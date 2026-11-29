type t = private { significant_digits : int; min_order : int; max_order : int }

val decode : Json.t -> t
val to_json : t -> Json.t

val max_wire_bytes : t -> int
(** Safe upper bound for the complete wire language; not a truncation limit. *)
