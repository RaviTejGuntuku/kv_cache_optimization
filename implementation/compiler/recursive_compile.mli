val compile :
  ?numeric_profile:Numeric_profile.t ->
  ?default_max_value_bytes:int ->
  ?default_max_items:int ->
  ?default_max_properties:int ->
  ?default_max_key_bytes:int ->
  max_output_bytes:int ->
  max_recursive_calls:int ->
  draft2019:bool ->
  draft6:bool ->
  draft7:bool ->
  draft4:bool ->
  Reference_graph.t ->
  Plan.t
(** Memoized AOT construction by canonical target and remaining recursive calls.
    Exhausted states are limit failures, never false-schema substitutions. *)
