type numeric_domain_cache
(** Compilation-local preparation cache. Domain keys include constraints,
    numeric profile, integer interpretation, and integer wire mode. *)

val create_numeric_domain_cache : unit -> numeric_domain_cache

type string_domain_cache
(** Compilation-local successful regex preparations, keyed by exact pattern
    and decoded minimum/maximum length. *)

val create_string_domain_cache : unit -> string_domain_cache

val compile :
  ?numeric_profile:Numeric_profile.t ->
  ?numeric_domains:numeric_domain_cache ->
  ?string_domains:string_domain_cache ->
  ?default_max_value_bytes:int ->
  ?default_max_items:int ->
  ?default_max_properties:int ->
  ?default_max_key_bytes:int ->
  ?integer_wire:Numeric_language.integer_wire ->
  ?reference:(string -> string -> Plan.t) ->
  max_output_bytes:int ->
  string ->
  Schema.t ->
  Plan.t
(** Construct the typed generation plan or raise a typed diagnostic. Optional
    defaults bound otherwise-unbounded output item counts and canonical hole
    languages after normalization; they never rewrite validation predicates. *)
