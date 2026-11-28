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

let fail code path message = raise (Failure_code (code, path, message))

let code_name = function
  | Construction_unavailable -> "CONSTRUCTION_UNAVAILABLE"
  | Invalid_request -> "INVALID_REQUEST"
  | Invalid_schema -> "INVALID_SCHEMA"
  | Missing_dependency -> "MISSING_DEPENDENCY"
  | No_instance_within_limits -> "NO_INSTANCE_WITHIN_LIMITS"
  | Unsatisfiable_schema -> "UNSATISFIABLE_SCHEMA"
  | Unsupported_combination -> "UNSUPPORTED_COMBINATION"
  | Unsupported_dialect -> "UNSUPPORTED_DIALECT"
  | Unsupported_feature -> "UNSUPPORTED_FEATURE"
