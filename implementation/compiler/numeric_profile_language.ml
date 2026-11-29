open Regular_language

let literal text =
  Seq (List.init (String.length text) (fun i -> Chars [ Char.code text.[i] ]))

let power n = Z.pow (Z.of_int 10) n

(* A digit-DP state contains only the position, bound-prefix relations and
   modular residue. Prefixes with no multiple in their suffix interval are
   removed AOT; the serving runtime receives an ordinary byte DFA. *)
type state = {
  position : int;
  lower_tight : bool;
  upper_tight : bool;
  residue : Z.t;
  point_passed : bool;
}

let coefficient ~allow_trailing_zero ~point lower upper divisor =
  let low = Z.to_string lower and high = Z.to_string upper in
  let length = String.length high in
  assert (String.length low = length);
  let powers = Array.init (length + 1) power in
  (* With r digits remaining, prefixes p and q have the same divisibility
     condition on every suffix iff (p-q)*10^r = 0 modulo divisor. Keep the
     residue modulo that quotient, rather than distinguishing prefixes whose
     difference will be erased by the remaining decimal shifts. *)
  let residue_moduli =
    Array.init (length + 1) (fun position ->
        Z.divexact divisor (Z.gcd divisor powers.(length - position)))
  in
  let suffix text at =
    if at = length then Z.zero
    else Z.of_string (String.sub text at (length - at))
  in
  let lows = Array.init (length + 1) (suffix low)
  and highs = Array.init (length + 1) (suffix high) in
  let feasible state =
    let lo = if state.lower_tight then lows.(state.position) else Z.zero
    and hi =
      if state.upper_tight then highs.(state.position)
      else Z.pred powers.(length - state.position)
    in
    let remainder =
      Z.erem
        (Z.add (Z.mul state.residue powers.(length - state.position)) lo)
        divisor
    in
    let offset =
      if Z.equal remainder Z.zero then Z.zero else Z.sub divisor remainder
    in
    Z.compare (Z.add lo offset) hi <= 0
  in
  let states = Hashtbl.create 32 and rows = Hashtbl.create 32 in
  let pending = Queue.create () in
  let intern state =
    match Hashtbl.find_opt states state with
    | Some id -> id
    | None ->
        let id = Hashtbl.length states in
        Hashtbl.add states state id;
        Queue.add state pending;
        id
  in
  let initial =
    {
      position = 0;
      lower_tight = true;
      upper_tight = true;
      residue = Z.zero;
      point_passed = false;
    }
  in
  ignore (intern initial);
  while not (Queue.is_empty pending) do
    let state = Queue.take pending in
    let row = Array.make 128 (-1) in
    (if feasible state then
       if Some state.position = point && not state.point_passed then
         row.(Char.code '.') <- intern { state with point_passed = true }
       else if state.position < length then
         let lo =
           if state.lower_tight then Char.code low.[state.position] - 48 else 0
         and hi =
           if state.upper_tight then Char.code high.[state.position] - 48 else 9
         in
         for digit = lo to hi do
           let next =
             {
               position = state.position + 1;
               lower_tight = state.lower_tight && digit = lo;
               upper_tight = state.upper_tight && digit = hi;
               residue =
                 Z.erem
                   (Z.add (Z.mul state.residue (Z.of_int 10)) (Z.of_int digit))
                   residue_moduli.(state.position + 1);
               point_passed = state.point_passed;
             }
           in
           if
             (allow_trailing_zero || next.position <> length || digit <> 0)
             && feasible next
           then
             row.(digit + 48) <- intern next
         done);
    Hashtbl.add rows (Hashtbl.find states state) row
  done;
  let size = Hashtbl.length states in
  let accepting = Array.make size false in
  Hashtbl.iter
    (fun state id ->
      accepting.(id) <- state.position = length && Z.equal state.residue Z.zero)
    states;
  { transitions = Array.init size (Hashtbl.find rows); accepting }

let coefficient_bounds ~negative ~exponent maximum constraints =
  let reflect bound =
    Option.map
      (fun (b : Numeric_constraints.bound) ->
        { b with value = Decimal.negate b.value })
      bound
  in
  let lower, upper =
    if negative then
      (reflect constraints.Numeric_constraints.upper, reflect constraints.lower)
    else (constraints.lower, constraints.upper)
  in
  let maximum_decimal = Decimal.of_string (Z.to_string maximum) in
  let lower =
    match lower with
    | None -> Z.one
    | Some b ->
        let value = Decimal.shift b.value (-exponent) in
        if Decimal.compare value Decimal.zero < 0 then Z.one
        else if Decimal.compare value maximum_decimal > 0 then Z.succ maximum
        else
          Z.max Z.one
            (if b.inclusive then Decimal.ceil value
             else Z.succ (Decimal.floor value))
  in
  let upper =
    match upper with
    | None -> maximum
    | Some b ->
        let value = Decimal.shift b.value (-exponent) in
        if Decimal.compare value Decimal.zero < 0 then Z.zero
        else if Decimal.compare value maximum_decimal > 0 then maximum
        else
          Z.min maximum
            (if b.inclusive then Decimal.floor value
             else Z.pred (Decimal.ceil value))
  in
  (lower, upper)

type spelling = All_spellings | Canonical

let expression ?(spelling = All_spellings) ~integer profile constraints =
  let branches = ref [] in
  let allow_trailing_zero = spelling = All_spellings in
  if Numeric_constraints.accepts ~integer constraints Decimal.zero then
    branches :=
      [
        (match spelling with
        | Canonical -> literal "0"
        | All_spellings ->
            Seq
              [
                Alt [ literal ""; literal "-" ];
                literal "0";
                Alt
                  [
                    literal "";
                    Seq
                      [
                        literal ".";
                        Repeat (literal "0", 1, Some profile.Numeric_profile.significant_digits);
                      ];
                  ];
              ]);
      ];
  for
    exponent =
      profile.Numeric_profile.min_order - profile.significant_digits + 1
    to profile.max_order
  do
    let min_digits = max 1 (profile.min_order - exponent + 1)
    and max_digits =
      min profile.significant_digits (profile.max_order - exponent + 1)
    in
    let maximum = Z.pred (power max_digits) in
    let step =
      match constraints.Numeric_constraints.multiple with
      | None -> Some Z.one
      | Some value ->
          Decimal.coefficient_step ~digits:max_digits ~exponent value
    in
    let step =
      match step with
      | Some step when integer && exponent < 0 ->
          if exponent < -max_digits then None
          else Some (Z.lcm step (power (-exponent)))
      | other -> other
    in
    match step with
    | None -> ()
    | Some divisor
      when not allow_trailing_zero
           && Z.equal (Z.rem divisor (Z.of_int 10)) Z.zero -> ()
    | Some divisor ->
        List.iter
          (fun negative ->
            let lower, upper =
              coefficient_bounds ~negative ~exponent maximum constraints
            in
            if Z.compare lower upper <= 0 then
              let first = Z.mul (Z.cdiv lower divisor) divisor in
              if Z.compare first upper <= 0 then
                for
                  length = max min_digits (String.length (Z.to_string lower))
                  to String.length (Z.to_string upper)
                do
                  let lo = Z.max lower (power (length - 1))
                  and hi = Z.min upper (Z.pred (power length)) in
                  if Z.compare (Z.mul (Z.cdiv lo divisor) divisor) hi <= 0 then
                    (* Ordinary holes accept source spellings such as 1.050. Canonical
                       domains still keep one wire per value for distinct-item capacity. *)
                    let digits =
                      coefficient ~allow_trailing_zero ~point:None lo hi divisor
                    in
                    let exponent_form =
                      Seq
                        [
                          Automaton digits;
                          literal
                            (if exponent = 0 then ""
                             else "e" ^ string_of_int exponent);
                        ]
                    in
                    let fixed_form =
                      if exponent >= 0 then
                        Seq
                          [
                            Automaton digits; literal (String.make exponent '0');
                          ]
                      else if length <= -exponent then
                        Seq
                          [
                            literal ("0." ^ String.make (-exponent - length) '0');
                            Automaton digits;
                          ]
                      else
                        Automaton
                          (coefficient ~allow_trailing_zero
                             ~point:(Some (length + exponent))
                             lo hi divisor)
                    in
                    let forms =
                      match spelling with
                      | All_spellings -> Alt [ exponent_form; fixed_form ]
                      | Canonical ->
                          let exponent_length =
                            length
                            +
                            if exponent = 0 then 0
                            else 1 + String.length (string_of_int exponent)
                          in
                          let fixed_length =
                            if exponent >= 0 then length + exponent
                            else if length <= -exponent then 2 - exponent
                            else length + 1
                          in
                          if fixed_length <= exponent_length then fixed_form
                          else exponent_form
                    in
                    branches :=
                      Seq [ literal (if negative then "-" else ""); forms ]
                      :: !branches
                done)
          [ false; true ]
  done;
  Alt (List.rev !branches)
