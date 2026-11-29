type byte_range = int * int
(** Compact canonical JSON-string bytes for one Unicode scalar, without quotes.
*)

type path = byte_range list

val except : int list -> path list
(** All Unicode scalar values except a finite set, including canonical escapes.
    Surrogates and malformed UTF-8 never occur. No code-point enumeration. *)

val included : int list -> path list
(** Exact compact wire language for a finite set of Unicode scalars. *)
