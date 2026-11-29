type t =
  | Null
  | Boolean of bool
  | Number of Decimal.t
  | String of string
  | Array of t list
  | Object of (string * t) list

val of_json : string -> Json.t -> t
val wire : t -> string
val equal : t -> t -> bool
val within_profile : Numeric_profile.t -> t -> bool
