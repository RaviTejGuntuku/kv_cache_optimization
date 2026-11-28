val compile : minimum:int -> maximum:int -> (bool * int) list -> int list list
(** Exact minimum suffix bytes for each (next field, emitted count). Each input
    is (required, key/colon/minimum-value bytes). Costs include commas but not
    braces. -1 denotes an infeasible completion. *)
