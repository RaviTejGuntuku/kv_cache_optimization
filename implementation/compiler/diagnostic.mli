type code =
  | Construction_unavailable
  | Invalid_request
  | Invalid_schema
  | Missing_dependency
  | No_instance_within_limits
  | Unsatisfiable_schema
  | Unsupported_combination
  | Unsupported_dialect
  | Unsupported_feature

exception Failure_code of code * string * string

val fail : code -> string -> string -> 'a
val code_name : code -> string
