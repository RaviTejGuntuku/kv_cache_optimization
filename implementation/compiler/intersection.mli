val deterministic : Schema.t -> Schema.t -> Schema.t option
(** Exact supported intersection; None means a constructor is missing, not
    that the intersection is empty. *)

val conjunction : Schema.assertions -> Schema.t option
(** Exact deterministic allOf reduction, or None when the AST must be retained
    for lowering (regular products or unsupported constructors). Object and
    positional-array scopes remain local. *)

val typed_regular_parts : Schema.t -> Schema.assertions list option
(** Local regular string conjunction with an explicit string type. Parts retain
    every pattern and length assertion for exact DFA-product lowering. *)
