exception Unsupported of string

val compile :
  numeric_profile:Numeric_profile.t option ->
  max_bytes:int ->
  schema:Json.t ->
  Plan.t ->
  Plan.canonical_domain
(** Construct one canonical wire per supported semantic value from typed plans.
    Closed independent records, scalar leaves and their unions are supported. No
    value or optional-field-subset enumeration is performed. *)
