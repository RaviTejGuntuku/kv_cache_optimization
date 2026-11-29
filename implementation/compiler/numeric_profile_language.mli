type spelling =
  | All_spellings
  | Canonical
      (** Canonical retains one shortest supported wire per exact decimal value,
          choosing fixed notation on ties. Ordinary scalar holes retain both
          forms. *)

val expression :
  ?spelling:spelling ->
  integer:bool ->
  Numeric_profile.t ->
  Numeric_constraints.t ->
  Regular_language.expr
(** Exact finite decimal values with at most significant_digits digits and
    min_order <= floor(log10(abs(value))) <= max_order; zero is included.
    Retains fixed-point and coefficient/exponent spellings for byte feasibility.
*)
