type t
val create : ?legacy_ids:bool -> tuple_items:bool -> Json.t -> t
val target : t -> string -> string -> string * Json.t
(** Resolve against bundled resources and resource-scoped anchors. Legacy IDs
    select Draft 6/7 plain-name fragments and ignored reference-sibling IDs.
    No network access. Return canonical source location and schema. *)
