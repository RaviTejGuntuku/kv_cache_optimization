val inherit_requirements : Schema.assertions -> Schema.t -> Schema.t
(** Intersect an object-typed parent's required fields with one alternative,
    preserving each child's property/additionalProperties scope. *)

val disjoint : Schema.t -> Schema.t -> bool
(** Sufficient proof from distinct primitive types or disjoint finite values
    of a field required by both object alternatives. *)
