val candidates : Schema.assertions -> Json.t list option
(** A complete finite superset from an explicit enum/const or a finite allOf
    conjunct. Schema policy validation must precede this extraction. *)

val compile :
  ?numeric_profile:Numeric_profile.t ->
  string ->
  Schema.t ->
  Json.t list ->
  Literal_value.t list
(** Exact compile-time filtering of explicit finite candidates. Unsupported
    sibling assertions are rejected rather than silently omitted. *)
