type code =
  | Construction_unavailable
  | Invalid_request
  | Invalid_schema
  | Missing_dependency
  | Empty_within_generation_domain
  | No_instance_within_limits
  | Resource_profile_unavailable
  | Unsatisfiable_schema
  | Unsupported_combination
  | Unsupported_dialect
  | Unsupported_feature

exception Failure_code of code * string * string

val fail : code -> string -> string -> 'a
val code_name : code -> string
val limit_failures : (string * string) list ref
(** Budget failures encountered, including ones caught by alternative lowering. *)

val schema_preserving : bool ref
(** CLI-selected schema lowering never drops alternatives due to resources. *)
