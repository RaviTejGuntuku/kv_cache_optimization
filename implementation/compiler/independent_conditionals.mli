type component = { names : string list; open_keys : bool; schema : Schema.t }
val partition : Schema.assertions -> component list option
(** Separate isolated conditional groups by owned field names. No joint branch
    enumeration. None leaves unsupported interactions to ordinary lowering. *)
