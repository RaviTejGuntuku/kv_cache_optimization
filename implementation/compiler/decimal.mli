type t
(** Arbitrary-precision decimal arithmetic for compile-time numeric assertions.
    Exponents are not expanded into strings or powers of ten. *)

val of_string : string -> t
val zero : t
val least_common_multiple : t -> t -> t
(** Positive rational-decimal LCM, without expanding decimal exponents. *)

val compare : t -> t -> int
val is_integer : t -> bool
val is_multiple : t -> t -> bool
val to_string : t -> string
val floor : t -> Z.t
val ceil : t -> Z.t
val negate : t -> t
val shift : t -> int -> t
val coefficient_step : digits:int -> exponent:int -> t -> Z.t option
