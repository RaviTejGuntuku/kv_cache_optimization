type object_keys = All_keys | Named_keys of string list | Unknown_keys
val object_keys : Schema.t -> object_keys
(** Keys evaluated on every successful object instance. Tracks deterministic
    same-instance conjunctions; branch-dependent annotations remain unknown. *)

type array_items = All_items | Prefix_items of int | Unknown_items
val array_items : Schema.t -> array_items
(** Exact deterministic prefixes, explicit item rules and constant contains.
    Nonconstant matching annotations remain unknown. *)
