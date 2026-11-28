type t = { coefficient : Z.t; exponent : Z.t }
(** Exact finite decimal values, without exponent expansion. *)

let of_string text =
  let invalid () = invalid_arg "Expected a finite JSON number" in
  let size = String.length text and position = ref 0 in
  let digit () =
    !position < size && text.[!position] >= '0' && text.[!position] <= '9'
  in
  let take_digits () =
    let start = !position in
    while digit () do
      incr position
    done;
    if start = !position then invalid ();
    String.sub text start (!position - start)
  in
  let negative =
    if size > 0 && text.[0] = '-' then (
      incr position;
      true)
    else false
  in
  if not (digit ()) then invalid ();
  let whole =
    if text.[!position] = '0' then (
      incr position;
      "0")
    else take_digits ()
  in
  let fraction =
    if !position < size && text.[!position] = '.' then (
      incr position;
      take_digits ())
    else ""
  in
  let exponent =
    if !position < size && (text.[!position] = 'e' || text.[!position] = 'E')
    then (
      incr position;
      let negative =
        if !position < size && (text.[!position] = '+' || text.[!position] = '-')
        then (
          let result = text.[!position] = '-' in
          incr position;
          result)
        else false
      in
      let value = Z.of_string (take_digits ()) in
      if negative then Z.neg value else value)
    else Z.zero
  in
  if !position <> size then invalid ();
  let digits = whole ^ fraction in
  let last = ref (String.length digits - 1) in
  while !last >= 0 && digits.[!last] = '0' do
    decr last
  done;
  if !last < 0 then { coefficient = Z.zero; exponent = Z.zero }
  else
    let trailing = String.length digits - 1 - !last in
    let coefficient = Z.of_string (String.sub digits 0 (!last + 1)) in
    {
      coefficient = (if negative then Z.neg coefficient else coefficient);
      exponent = Z.add exponent (Z.of_int (trailing - String.length fraction));
    }

let compare left right =
  let sign = Int.compare (Z.sign left.coefficient) (Z.sign right.coefficient) in
  if sign <> 0 then sign
  else if Z.equal left.coefficient Z.zero then 0
  else
    let a = Z.to_string (Z.abs left.coefficient)
    and b = Z.to_string (Z.abs right.coefficient) in
    let magnitude =
      Z.compare
        (Z.add (Z.of_int (String.length a)) left.exponent)
        (Z.add (Z.of_int (String.length b)) right.exponent)
    in
    let lexical () =
      let rec loop i =
        if i >= max (String.length a) (String.length b) then 0
        else
          let ac = if i < String.length a then a.[i] else '0'
          and bc = if i < String.length b then b.[i] else '0' in
          let order = Char.compare ac bc in
          if order = 0 then loop (i + 1) else order
      in
      loop 0
    in
    Z.sign left.coefficient * if magnitude <> 0 then magnitude else lexical ()

let zero = { coefficient = Z.zero; exponent = Z.zero }

let least_common_multiple a b =
  if compare a zero <= 0 || compare b zero <= 0 then
    invalid_arg "Decimal LCM requires positive values";
  let factors value =
    let remove prime n =
      let rec loop count n =
        let quotient, remainder = Z.ediv_rem n prime in
        if Z.equal remainder Z.zero then loop (count + 1) quotient
        else (count, n)
      in
      loop 0 n
    in
    let twos, rest = remove (Z.of_int 2) value.coefficient in
    let fives, rest = remove (Z.of_int 5) rest in
    (Z.add value.exponent (Z.of_int twos),
     Z.add value.exponent (Z.of_int fives), rest)
  in
  let a2, a5, ar = factors a and b2, b5, br = factors b in
  let twos = Z.max a2 b2 and fives = Z.max a5 b5 in
  let exponent = Z.min twos fives in
  (* These differences are bounded by coefficient factor counts, even when
     either decimal exponent is huge. Never expand 10^exponent. *)
  let coefficient =
    Z.mul (Z.lcm ar br)
      (Z.mul (Z.pow (Z.of_int 2) (Z.to_int (Z.sub twos exponent)))
         (Z.pow (Z.of_int 5) (Z.to_int (Z.sub fives exponent))))
  in
  { coefficient; exponent }

let is_integer value =
  Z.equal value.coefficient Z.zero || Z.sign value.exponent >= 0

let is_multiple value divisor =
  if compare divisor zero <= 0 then invalid_arg "multipleOf must be positive";
  if Z.equal value.coefficient Z.zero then true
  else
    let delta = Z.sub value.exponent divisor.exponent in
    (* Normalized coefficients have no trailing decimal zero. A negative delta
     would require the numerator to have such a zero. *)
    if Z.sign delta < 0 then false
    else
      let denominator =
        Z.divexact
          (Z.abs divisor.coefficient)
          (Z.gcd value.coefficient divisor.coefficient)
      in
      let remove prime n =
        let rec loop count n =
          let quotient, remainder = Z.ediv_rem n prime in
          if Z.equal remainder Z.zero then loop (count + 1) quotient
          else (count, n)
        in
        loop 0 n
      in
      let twos, rest = remove (Z.of_int 2) denominator in
      let fives, rest = remove (Z.of_int 5) rest in
      Z.equal rest Z.one && Z.compare delta (Z.of_int (max twos fives)) >= 0

let to_string value =
  Z.to_string value.coefficient
  ^
  if Z.equal value.exponent Z.zero then "" else "e" ^ Z.to_string value.exponent

let floor value =
  if Z.equal value.coefficient Z.zero then Z.zero
  else if Z.sign value.exponent >= 0 then (
    if not (Z.fits_int value.exponent) then
      invalid_arg "Decimal expansion exceeds addressable memory";
    Z.mul value.coefficient (Z.pow (Z.of_int 10) (Z.to_int value.exponent)))
  else
    let digits = String.length (Z.to_string (Z.abs value.coefficient)) in
    let scale = Z.neg value.exponent in
    if Z.compare scale (Z.of_int digits) >= 0 then
      if Z.sign value.coefficient < 0 then Z.minus_one else Z.zero
    else Z.fdiv value.coefficient (Z.pow (Z.of_int 10) (Z.to_int scale))

let ceil value =
  Z.neg (floor { value with coefficient = Z.neg value.coefficient })

let negate value = { value with coefficient = Z.neg value.coefficient }

let shift value exponent =
  { value with exponent = Z.add value.exponent (Z.of_int exponent) }

(* Least positive integer c for which c * 10^exponent is a multiple of value.
   None means that every such c exceeds the supplied coefficient limit. *)
let coefficient_step ~digits ~exponent value =
  let coefficient = Z.abs value.coefficient in
  let delta = Z.sub value.exponent (Z.of_int exponent) in
  let within value =
    if String.length (Z.to_string value) > digits then None else Some value
  in
  if Z.sign delta >= 0 then
    if
      Z.compare delta
        (Z.of_int (digits - String.length (Z.to_string coefficient)))
      > 0
    then None
    else within (Z.mul coefficient (Z.pow (Z.of_int 10) (Z.to_int delta)))
  else
    let remove factor value =
      let rec loop value remaining =
        if Z.sign remaining > 0 && Z.equal (Z.rem value factor) Z.zero then
          loop (Z.div value factor) (Z.pred remaining)
        else value
      in
      loop value (Z.neg delta)
    in
    within (remove (Z.of_int 5) (remove (Z.of_int 2) coefficient))
