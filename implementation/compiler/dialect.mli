val portable_unversioned : Json.t -> Json.t
(** Accept only dialect-invariant common assertions for unversioned URIs.
    All other unversioned schemas still require an explicit version. *)

val draft7_uri : string -> bool
val is_draft7 : Json.t -> bool
val draft6_uri : string -> bool
val is_draft6 : Json.t -> bool
val shared_draft6 : string -> Json.t -> Json.t
val draft2019_uri : string -> bool
val is_draft2019 : Json.t -> bool
val shared_draft2019 : string -> Json.t -> Json.t

val shared_draft7 : string -> Json.t -> Json.t
(** Translate resolved schemas in the explicitly checked shared Draft-07 subset.
    Reject dialect-specific assertions instead of silently changing meaning. *)

val draft4_uri : string -> bool
val is_draft4 : Json.t -> bool
val shared_draft4 : string -> Json.t -> Json.t
