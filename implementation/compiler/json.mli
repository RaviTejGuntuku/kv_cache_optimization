type t =
  [ `Null
  | `Bool of bool
  | `Int of int
  | `Number of string
  | `String of string
  | `List of t list
  | `Assoc of (string * t) list ]
(** Exact JSON source representation. [Number] contains a validated numeric
    lexeme, including decimal/exponent notation and integers outside the machine
    range. *)

val from_file : string -> t
val from_string : string -> t
val to_string : t -> string

module Util : sig
  exception Type_error of string * t

  val to_list : t -> t list
end

val canonical_string : string -> string
(** UTF-8 string wire shared with the native runtime: short escapes, lowercase
    control escapes, and otherwise raw UTF-8 (including DEL). *)
