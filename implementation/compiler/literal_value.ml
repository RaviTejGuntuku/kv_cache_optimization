(** JSON values with exact decimal equality and one compact canonical wire.
    Object member order and alternate numeric lexemes do not distinguish values.
*)
type t =
  | Null
  | Boolean of bool
  | Number of Decimal.t
  | String of string
  | Array of t list
  | Object of (string * t) list

let rec of_json path = function
  | `Null -> Null
  | `Bool value -> Boolean value
  | `Int value -> Number (Decimal.of_string (string_of_int value))
  | `Number value -> Number (Decimal.of_string value)
  | `String value -> String value
  | `Int_array values ->
      Array (Array.to_list (Array.map (fun n -> Number (Decimal.of_string (string_of_int n))) values))
  | `List values ->
      Array
        (List.mapi
           (fun i value -> of_json (path ^ "/" ^ string_of_int i) value)
           values)
  | `Assoc fields ->
      Schema_json.unique path fields;
      Object
        (List.sort
           (fun (a, _) (b, _) -> String.compare a b)
           (List.map
              (fun (name, value) ->
                (name, of_json (path ^ "/" ^ Schema_json.escape name) value))
              fields))

let number_parts value =
  match String.split_on_char 'e' (Decimal.to_string value) with
  | [ coefficient ] -> (coefficient, Z.zero)
  | [ coefficient; exponent ] -> (coefficient, Z.of_string exponent)
  | _ -> assert false

let number_wire value =
  let scientific = Decimal.to_string value in
  let coefficient, exponent = number_parts value in
  let negative = coefficient.[0] = '-' in
  let digits =
    if negative then String.sub coefficient 1 (String.length coefficient - 1)
    else coefficient
  in
  let length = String.length digits in
  let point = Z.add (Z.of_int length) exponent in
  let fixed_length =
    if Z.sign exponent >= 0 then point
    else if Z.sign point > 0 then Z.of_int (length + 1)
    else Z.sub (Z.of_int (length + 2)) point
  in
  let fixed_length =
    Z.add fixed_length (Z.of_int (if negative then 1 else 0))
  in
  if Z.compare fixed_length (Z.of_int (String.length scientific)) > 0 then
    scientific
  else
    let fixed =
      if Z.sign exponent >= 0 then digits ^ String.make (Z.to_int exponent) '0'
      else if Z.sign point > 0 then
        let point = Z.to_int point in
        String.sub digits 0 point ^ "."
        ^ String.sub digits point (length - point)
      else "0." ^ String.make (Z.to_int (Z.neg point)) '0' ^ digits
    in
    (if negative then "-" else "") ^ fixed

let rec wire = function
  | Null -> "null"
  | Boolean value -> string_of_bool value
  | Number value -> number_wire value
  | String value -> Json.canonical_string value
  | Array values -> "[" ^ String.concat "," (List.map wire values) ^ "]"
  | Object fields ->
      "{"
      ^ String.concat ","
          (List.map
             (fun (name, value) ->
               Json.canonical_string name ^ ":" ^ wire value)
             fields)
      ^ "}"

let equal a b = wire a = wire b

let rec within_profile (profile : Numeric_profile.t) = function
  | Number value when Decimal.compare value Decimal.zero <> 0 ->
      let coefficient, exponent = number_parts value in
      let precision =
        String.length coefficient - if coefficient.[0] = '-' then 1 else 0
      in
      let order = Z.add exponent (Z.of_int (precision - 1)) in
      precision <= profile.significant_digits
      && Z.compare order (Z.of_int profile.min_order) >= 0
      && Z.compare order (Z.of_int profile.max_order) <= 0
  | Array values -> List.for_all (within_profile profile) values
  | Object fields ->
      List.for_all (fun (_, value) -> within_profile profile value) fields
  | _ -> true
