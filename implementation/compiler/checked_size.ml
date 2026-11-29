(** Representation checks, not a schema-size policy. *)
let represent value =
  if not (Z.fits_int value) then
    Diagnostic.fail Diagnostic.Resource_profile_unavailable "#"
      "Derived size exceeds the native integer representation";
  Z.to_int value

let add left right = represent (Z.add (Z.of_int left) (Z.of_int right))
let mul left right = represent (Z.mul (Z.of_int left) (Z.of_int right))
