type t = {
  matching_prefix : int array;
  other_prefix : int array;
  cost_by_count : int option array;
}
(** AOT completion costs for disjoint unique-item partitions. These tables
    describe feasibility, not a selected assignment or output ordering. *)

val compile :
  max_items:int ->
  max_bytes:int ->
  min_contains:int ->
  max_contains:int ->
  matching:Finite_capacity.t option ->
  other:Finite_capacity.t option ->
  t
(** Prefix entries are exact cheapest distinct-value byte costs, without array
    punctuation, up to the item/byte limits. [cost_by_count.(n)] includes
    brackets and commas and respects matching bounds; None means no completion
    within the supplied limits. Capacities must be saturated at least at
    [max_items]. Time and space are linear in histogram sizes plus [max_items].
*)
