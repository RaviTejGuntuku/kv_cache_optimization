val local_refs : ?draft7:bool -> ?draft4:bool -> ?tuple_items:bool -> Json.t -> Json.t
(** Resolve supported document-local static references; reject unsupported
    scopes. *)

val reference_graph :
  ?draft7:bool -> ?draft4:bool -> ?tuple_items:bool -> Json.t -> Reference_graph.t
(** Finite graph of reachable schema locations. References share target nodes;
    annotations and unused definitions do not create evaluation edges. *)
