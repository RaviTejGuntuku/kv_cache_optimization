type bound = { value : Decimal.t; inclusive : bool }
(** Exact numeric assertion normalization. Constructors still choose a wire
    codec. *)

type t = {
  lower : bound option;
  upper : bound option;
  multiple : Decimal.t option;
}

let empty = { lower = None; upper = None; multiple = None }

let stronger_lower a b =
  match (a, b) with
  | None, b -> b
  | a, None -> a
  | Some a, Some b ->
      let order = Decimal.compare a.value b.value in
      if order > 0 then Some a
      else if order < 0 then Some b
      else Some { a with inclusive = a.inclusive && b.inclusive }

let stronger_upper a b =
  match (a, b) with
  | None, b -> b
  | a, None -> a
  | Some a, Some b ->
      let order = Decimal.compare a.value b.value in
      if order < 0 then Some a
      else if order > 0 then Some b
      else Some { a with inclusive = a.inclusive && b.inclusive }

let intersect a b =
  {
    lower = stronger_lower a.lower b.lower;
    upper = stronger_upper a.upper b.upper;
    multiple =
      (match (a.multiple, b.multiple) with
      | None, value | value, None -> value
      | Some a, Some b -> Some (Decimal.least_common_multiple a b));
  }

let decode path fields =
  let number keyword =
    match List.assoc_opt keyword fields with
    | None -> None
    | Some value ->
        let text =
          match value with
          | `Int n -> string_of_int n
          | `Number text -> text
          | _ ->
              Diagnostic.fail Invalid_schema
                (path ^ "/" ^ keyword)
                "Expected numeric assertion"
        in
        Some (Decimal.of_string text)
  in
  let bound inclusive = Option.map (fun value -> { value; inclusive }) in
  let lower =
    stronger_lower
      (bound true (number "minimum"))
      (bound false (number "exclusiveMinimum"))
  and upper =
    stronger_upper
      (bound true (number "maximum"))
      (bound false (number "exclusiveMaximum"))
  in
  let multiple = number "multipleOf" in
  (match multiple with
  | Some value when Decimal.compare value Decimal.zero <= 0 ->
      Diagnostic.fail Invalid_schema (path ^ "/multipleOf")
        "multipleOf must be positive"
  | _ -> ());
  { lower; upper; multiple }

let interval_empty constraints =
  match (constraints.lower, constraints.upper) with
  | Some lower, Some upper ->
      let order = Decimal.compare lower.value upper.value in
      order > 0 || (order = 0 && not (lower.inclusive && upper.inclusive))
  | _ -> false

let accepts ~integer constraints value =
  ((not integer) || Decimal.is_integer value)
  && Option.fold ~none:true
       ~some:(fun bound ->
         let order = Decimal.compare value bound.value in
         order > 0 || (order = 0 && bound.inclusive))
       constraints.lower
  && Option.fold ~none:true
       ~some:(fun bound ->
         let order = Decimal.compare value bound.value in
         order < 0 || (order = 0 && bound.inclusive))
       constraints.upper
  && Option.fold ~none:true
       ~some:(Decimal.is_multiple value)
       constraints.multiple
