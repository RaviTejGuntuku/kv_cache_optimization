open Regular_language

exception Unsupported of string
(** Constructive numeric fragments. Intervals are languages, not value lists. *)

exception Empty

type integer_wire = Mathematical | Digits_only

type compiled = {
  integer : bool;
  integer_wire : integer_wire;
  constraints_json : string;
  constraints : Numeric_constraints.t;
  excluded : Decimal.t list;
  automaton : Regular_language.dfa;
  min_bytes : int;
  max_bytes : int option;
}

let literal text =
  Seq (List.init (String.length text) (fun i -> Chars [ Char.code text.[i] ]))

let digit = Chars (List.init 10 (fun i -> Char.code '0' + i))
let nonzero = Chars (List.init 9 (fun i -> Char.code '1' + i))
let optional expr = Repeat (expr, 0, Some 1)
let natural = Seq [ nonzero; Repeat (digit, 0, None) ]

let union = function
  | [] -> raise Empty
  | [ pattern ] -> pattern
  | patterns -> Alt patterns

let digits n = Repeat (digit, n, Some n)

let rec same_width lower upper =
  let size = String.length lower in
  if lower = upper then literal lower
  else if lower = String.make size '0' && upper = String.make size '9' then
    digits size
  else
    let a = lower.[0] and b = upper.[0] in
    let rest text = String.sub text 1 (size - 1) in
    if a = b then
      Seq [ literal (String.make 1 a); same_width (rest lower) (rest upper) ]
    else
      let low =
        Seq
          [
            literal (String.make 1 a);
            same_width (rest lower) (String.make (size - 1) '9');
          ]
      and high =
        Seq
          [
            literal (String.make 1 b);
            same_width (String.make (size - 1) '0') (rest upper);
          ]
      in
      let middle =
        if Char.code b - Char.code a > 1 then
          [
            Seq
              [
                Chars
                  (List.init
                     (Char.code b - Char.code a - 1)
                     (fun i -> Char.code a + 1 + i));
                digits (size - 1);
              ];
          ]
        else []
      in
      union ([ low ] @ middle @ [ high ])

let natural_interval lower upper =
  let a = Z.to_string lower and b = Z.to_string upper in
  List.init
    (String.length b - String.length a + 1)
    (fun offset ->
      let length = String.length a + offset in
      let low = if offset = 0 then a else "1" ^ String.make (length - 1) '0'
      and high =
        if length = String.length b then b else String.make length '9'
      in
      same_width low high)
  |> union

let magnitude_interval lower upper =
  let powers = String.length (Z.to_string upper) in
  let scale = ref Z.one and alternatives = ref [] in
  for exponent = 0 to powers - 1 do
    let low = Z.cdiv lower !scale and high = Z.fdiv upper !scale in
    let low = if exponent = 0 then low else Z.max Z.one low in
    if Z.compare low high <= 0 then
      alternatives :=
        Seq
          [
            natural_interval low high;
            literal (if exponent = 0 then "" else "e" ^ string_of_int exponent);
          ]
        :: !alternatives;
    scale := Z.mul !scale (Z.of_int 10)
  done;
  union (List.rev !alternatives)

let bounded_integer lower upper =
  let low =
    if lower.Numeric_constraints.inclusive then Decimal.ceil lower.value
    else Z.succ (Decimal.floor lower.value)
  and high =
    if upper.Numeric_constraints.inclusive then Decimal.floor upper.value
    else Z.pred (Decimal.ceil upper.value)
  in
  if Z.compare low high > 0 then raise Empty;
  let positive =
    if Z.sign high >= 0 then [ magnitude_interval (Z.max Z.zero low) high ]
    else []
  in
  let negative =
    if Z.sign low < 0 then
      [
        Seq
          [
            literal "-";
            magnitude_interval (Z.max Z.one (Z.neg high)) (Z.neg low);
          ];
      ]
    else []
  in
  union (negative @ positive)

let natural_at_least lower =
  let lower = Z.max Z.one lower in
  let length = String.length (Z.to_string lower) in
  union
    [
      natural_interval lower (Z.pred (Z.pow (Z.of_int 10) length));
      Seq [ nonzero; Repeat (digit, length, None) ];
    ]

let magnitude_at_least lower =
  let lower = Z.max Z.one lower in
  let length = String.length (Z.to_string lower) in
  let scale = ref Z.one and branches = ref [] in
  for exponent = 0 to length - 1 do
    branches :=
      Seq
        [
          natural_at_least (Z.cdiv lower !scale);
          literal (if exponent = 0 then "" else "e" ^ string_of_int exponent);
        ]
      :: !branches;
    scale := Z.mul !scale (Z.of_int 10)
  done;
  union
    (List.rev !branches
    @ [ Seq [ natural; literal "e"; natural_at_least (Z.of_int length) ] ])

let integer_at_least lower =
  if Z.sign lower > 0 then magnitude_at_least lower
  else
    union
      ([ literal "0"; magnitude_at_least Z.one ]
      @
      if Z.sign lower < 0 then
        [ Seq [ literal "-"; magnitude_interval Z.one (Z.neg lower) ] ]
      else [])

let integer_at_most upper =
  if Z.sign upper < 0 then Seq [ literal "-"; magnitude_at_least (Z.neg upper) ]
  else
    union
      [
        Seq [ literal "-"; magnitude_at_least Z.one ];
        magnitude_interval Z.zero upper;
      ]

let compile_with_spelling ~spelling ~integer_wire ?profile ~integer constraints
    =
  let one = Decimal.of_string "1" in
  (match (profile, constraints.Numeric_constraints.multiple) with
  | Some _, _ -> ()
  | None, None -> ()
  | None, Some multiple when integer && Decimal.is_multiple one multiple -> ()
  | None, Some _ -> raise (Unsupported "General multipleOf constructor pending"));
  let positive =
    Seq
      [
        Alt
          [
            Seq
              [
                natural; optional (Seq [ literal "."; Repeat (digit, 1, None) ]);
              ];
            Seq
              [
                literal "0.";
                Repeat (literal "0", 0, None);
                nonzero;
                Repeat (digit, 0, None);
              ];
          ];
        optional
          (Seq [ literal "e"; optional (literal "-"); Repeat (digit, 1, None) ]);
      ]
  in
  let zero_or inclusive pattern =
    if inclusive then union [ literal "0"; pattern ] else pattern
  in
  let pattern =
    match profile with
    | Some profile ->
        Numeric_profile_language.expression ~spelling ~integer profile
          constraints
    | None -> (
        match (constraints.lower, constraints.upper) with
        | Some lower, Some upper when integer -> bounded_integer lower upper
        | Some lower, None when integer ->
            integer_at_least
              (if lower.inclusive then Decimal.ceil lower.value
               else Z.succ (Decimal.floor lower.value))
        | None, Some upper when integer ->
            integer_at_most
              (if upper.inclusive then Decimal.floor upper.value
               else Z.pred (Decimal.ceil upper.value))
        | None, None when integer ->
            union
              [
                integer_at_least Z.zero;
                Seq [ literal "-"; magnitude_at_least Z.one ];
              ]
        | Some lower, None when Decimal.compare lower.value Decimal.zero = 0 ->
            zero_or lower.inclusive positive
        | None, Some upper when Decimal.compare upper.value Decimal.zero = 0 ->
            zero_or upper.inclusive (Seq [ literal "-"; positive ])
        | Some lower, Some upper
          when Decimal.compare lower.value Decimal.zero = 0
               && Decimal.compare upper.value Decimal.zero = 0
               && lower.inclusive && upper.inclusive ->
            literal "0"
        | _ ->
            raise (Unsupported "General numeric interval constructor pending"))
  in
  let bound_field inclusive exclusive = function
    | None -> []
    | Some (bound : Numeric_constraints.bound) ->
        [
          ( (if bound.inclusive then inclusive else exclusive),
            `Number (Decimal.to_string bound.value) );
        ]
  in
  let fields =
    [ ("type", `String (if integer then "integer" else "number")) ]
    @ bound_field "minimum" "exclusiveMinimum" constraints.lower
    @ bound_field "maximum" "exclusiveMaximum" constraints.upper
    @
    match constraints.multiple with
    | None -> []
    | Some value -> [ ("multipleOf", `Number (Decimal.to_string value)) ]
  in
  let automaton, min_bytes = Regular_language.compile_expr pattern in
  let automaton, min_bytes =
    if integer && integer_wire = Digits_only then
      let transitions =
        Array.map
          (fun row ->
            Array.mapi
              (fun byte target ->
                if
                  (byte >= Char.code '0' && byte <= Char.code '9')
                  || byte = Char.code '-'
                then target
                else -1)
              row)
          automaton.transitions
      in
      Regular_language.compile_expr (Automaton { automaton with transitions })
    else (automaton, min_bytes)
  in
  let automaton =
    match profile with
    | None -> automaton
    | Some _ -> Regular_language.minimize_acyclic automaton
  in
  {
    integer;
    integer_wire = (if integer then integer_wire else Mathematical);
    constraints_json = Json.to_string (`Assoc fields);
    constraints;
    excluded = [];
    automaton;
    min_bytes;
    max_bytes = Option.map Numeric_profile.max_wire_bytes profile;
  }

let compile ?(integer_wire = Mathematical) ?profile ~integer constraints =
  compile_with_spelling ~spelling:Numeric_profile_language.All_spellings
    ~integer_wire ?profile ~integer constraints

let compile_canonical ~profile ~integer constraints =
  compile_with_spelling ~spelling:Numeric_profile_language.Canonical
    ~integer_wire:Mathematical ~profile ~integer constraints

let partition plan predicate =
  let language =
    Regular_language.of_wire_expression ~pattern:"" ~min_chars:0 ~max_chars:None
      (Automaton plan.automaton)
  in
  let matching, other =
    Regular_language.partition language predicate.automaton
  in
  let wrap matches =
    Option.map (fun (language : Regular_language.compiled) ->
        let assertion = Json.from_string predicate.constraints_json in
        let assertion =
          if matches then assertion else `Assoc [ ("not", assertion) ]
        in
        {
          plan with
          automaton = language.automaton;
          min_bytes = language.min_bytes;
          max_bytes = language.max_bytes;
          constraints_json =
            Json.to_string
              (`Assoc
                 [
                   ( "allOf",
                     `List [ Json.from_string plan.constraints_json; assertion ]
                   );
                 ]);
        })
  in
  (wrap true matching, wrap false other)

let exclude ?profile plan values =
  let excluded =
    List.sort_uniq Decimal.compare (plan.excluded @ values)
    |> List.filter
         (Numeric_constraints.accepts ~integer:plan.integer plan.constraints)
  in
  if excluded = plan.excluded then plan
  else
    let language =
      Regular_language.of_wire_expression ~pattern:"" ~min_chars:0
        ~max_chars:None (Automaton plan.automaton)
    in
    let language =
      List.fold_left
        (fun language value ->
          let point =
            {
              Numeric_constraints.empty with
              lower = Some { value; inclusive = true };
              upper = Some { value; inclusive = true };
            }
          in
          let predicate =
            try
              Some
                (compile ~integer_wire:plan.integer_wire ?profile
                   ~integer:plan.integer point)
            with Empty | Regular_language.Empty -> None
          in
          match predicate with
          | None -> language
          | Some predicate -> (
              match
                snd (Regular_language.partition language predicate.automaton)
              with
              | Some remaining -> remaining
              | None -> raise Empty))
        language excluded
    in
    let source = Json.from_string plan.constraints_json in
    let constraints_json =
      match source with
      | `Assoc fields ->
          Json.to_string
            (`Assoc
               (List.remove_assoc "not" fields
               @ [
                   ( "not",
                     `Assoc
                       [
                         ( "enum",
                           `List
                             (List.map
                                (fun value -> `Number (Decimal.to_string value))
                                excluded) );
                       ] );
                 ]))
      | _ -> assert false
    in
    {
      plan with
      excluded;
      constraints_json;
      automaton = language.automaton;
      min_bytes = language.min_bytes;
      max_bytes = language.max_bytes;
    }
