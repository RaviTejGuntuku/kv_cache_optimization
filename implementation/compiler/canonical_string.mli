val expression : minimum:int -> maximum:int option -> Regular_language.expr
(** One canonical UTF-8 JSON wire per Unicode-scalar string, constrained by
    decoded character count. No vocabulary or runtime dependency. *)

val literal : string -> Regular_language.expr
(** Exact byte literal, including UTF-8. *)
