type t = { significant_digits : int; min_order : int; max_order : int }

let decode json =
  let invalid () =
    Diagnostic.fail Diagnostic.Invalid_request "numeric_profile"
      "Expected significant_digits > 0 and min_order <= max_order (machine \
       integers)"
  in
  match json with
  | `Assoc fields ->
      let integer name =
        match List.assoc_opt name fields with
        | Some (`Int n) -> n
        | _ -> invalid ()
      in
      let significant_digits = integer "significant_digits"
      and min_order = integer "min_order"
      and max_order = integer "max_order" in
      if
        List.length fields <> 3
        || significant_digits <= 0 || min_order = min_int || max_order = max_int
        || Z.compare
             (Z.sub (Z.of_int min_order) (Z.of_int significant_digits))
             (Z.of_int min_int)
           <= 0
        || min_order > max_order
        || Z.compare
             (Z.sub (Z.of_int max_order) (Z.of_int min_order))
             (Z.of_int max_int)
           >= 0
      then invalid ();
      if
        Z.compare
          (Z.add
             (Z.sub (Z.of_int max_order) (Z.of_int min_order))
             (Z.of_int significant_digits))
          (Z.of_int max_int)
        >= 0
      then invalid ();
      if
        Z.compare
          (Z.add
             (Z.of_int significant_digits)
             (Z.add
                (Z.max
                   (Z.abs (Z.of_int min_order))
                   (Z.abs (Z.of_int max_order)))
                (Z.of_int 3)))
          (Z.of_int max_int)
        > 0
      then invalid ();
      if
        Z.compare
          (Z.add
             (Z.of_int significant_digits)
             (Z.of_int (String.length (string_of_int max_int) + 3)))
          (Z.of_int max_int)
        > 0
      then invalid ();
      { significant_digits; min_order; max_order }
  | _ -> invalid ()

let to_json profile =
  `Assoc
    [
      ("significant_digits", `Int profile.significant_digits);
      ("min_order", `Int profile.min_order);
      ("max_order", `Int profile.max_order);
    ]

let max_wire_bytes profile =
  let minimum_scale = profile.min_order - profile.significant_digits + 1 in
  let exponent_digits =
    String.length
      (string_of_int (max (abs minimum_scale) (abs profile.max_order)))
  in
  max
    (profile.significant_digits
    + max (abs profile.min_order) (abs profile.max_order)
    + 3)
    (profile.significant_digits + exponent_digits + 3)
