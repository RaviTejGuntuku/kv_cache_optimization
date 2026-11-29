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

let schema_preserving = ref false
let limit_failures = ref []

let fail code path message =
  let code = if !schema_preserving && code = No_instance_within_limits
    then Resource_profile_unavailable else code in
  (if code = No_instance_within_limits then
     limit_failures := (path, message) :: !limit_failures);
  raise (Failure_code (code, path, message))

let code_name = function
  | Construction_unavailable -> "CONSTRUCTION_UNAVAILABLE"
  | Invalid_request -> "INVALID_REQUEST"
  | Invalid_schema -> "INVALID_SCHEMA"
  | Missing_dependency -> "MISSING_DEPENDENCY"
  | Empty_within_generation_domain -> "EMPTY_WITHIN_GENERATION_DOMAIN"
  | No_instance_within_limits -> "NO_INSTANCE_WITHIN_LIMITS"
  | Resource_profile_unavailable -> "RESOURCE_PROFILE_UNAVAILABLE"
  | Unsatisfiable_schema -> "UNSATISFIABLE_SCHEMA"
  | Unsupported_combination -> "UNSUPPORTED_COMBINATION"
  | Unsupported_dialect -> "UNSUPPORTED_DIALECT"
  | Unsupported_feature -> "UNSUPPORTED_FEATURE"
