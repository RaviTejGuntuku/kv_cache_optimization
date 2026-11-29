val compile :
  ?key_bytes:int -> path:string -> max_bytes:int -> minimum:int -> maximum:int ->
  Plan.dictionary_plan -> Plan.dictionary_counts
(** Count disjoint canonical key domains AOT and reserve the cheapest distinct
    entries. Values remain independent; no key or value alternatives are enumerated. *)
