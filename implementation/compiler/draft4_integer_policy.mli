val check : Reference_graph.t -> unit
(** Reject lexical integer contexts whose composed/finite wire semantics are not
    implemented. Follow references and ignore unused definitions and payloads.
*)
