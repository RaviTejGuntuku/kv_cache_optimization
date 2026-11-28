val compile :
  ?numeric_profile:Numeric_profile.t ->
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
