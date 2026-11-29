type t
(** Compiler-owned model interface, independent of the native executable plan.
    Templates are parameterized by runtime target paths and source evidence. *)

val current : t

val sequential : Json.t
(** Sequential conversation policy; mask selection never changes schema semantics. *)

val to_json : t -> Json.t
(** Versioned additive metadata for the compiled response envelope. *)
