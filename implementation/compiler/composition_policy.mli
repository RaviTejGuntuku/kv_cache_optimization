val check : ?tuple_items:bool -> legacy:bool -> Reference_graph.t -> unit
(** Check same-instance applicator composition on the shared graph without
    expanding reference paths. Call after rejecting same-instance cycles. *)
