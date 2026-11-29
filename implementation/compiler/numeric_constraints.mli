type bound = { value : Decimal.t; inclusive : bool }

type t = {
  lower : bound option;
  upper : bound option;
  multiple : Decimal.t option;
}

val empty : t
val intersect : t -> t -> t
val decode : string -> (string * Json.t) list -> t
val interval_empty : t -> bool
val accepts : integer:bool -> t -> Decimal.t -> bool
