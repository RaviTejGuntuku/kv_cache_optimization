type t = private { by_length : int array; saturation : int }
(** Distinct canonical-wire counts, saturated independently at each length. The
    caller must establish one wire per semantic value. *)

val compute : ?max_bytes:int -> saturation:int -> Regular_language.dfa -> t
(** AOT dynamic programming; never enumerates accepted words. Requires positive
    saturation and either a finite language or an explicit maximum wire length.
    Cyclic languages remain compact. *)

val minimum_cost : t -> used_by_length:int array -> count:int -> Z.t option
(** Exact cheapest remaining wire cost for count <= saturation / 2, provided at
    most saturation / 2 distinct accepted wires were previously used. None means
    insufficient remaining capacity. Excludes array punctuation. *)
