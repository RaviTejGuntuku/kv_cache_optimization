let words (dfa : Regular_language.dfa) =
  let rec visit state prefix =
    let suffixes =
      Array.to_list dfa.transitions.(state)
      |> List.mapi (fun byte target ->
          if target < 0 then []
          else visit target (prefix ^ String.make 1 (Char.chr byte)))
      |> List.concat
    in
    if dfa.accepting.(state) then prefix :: suffixes else suffixes
  in
  visit 0 ""

let profile =
  Numeric_profile.decode
    (`Assoc
       [
         ("significant_digits", `Int 2);
         ("min_order", `Int (-1));
         ("max_order", `Int 2);
       ])

let language spelling integer constraints =
  Numeric_profile_language.expression ~spelling ~integer profile constraints
  |> Regular_language.compile_expr |> fst |> Regular_language.minimize_acyclic

let () =
  List.iter
    (fun integer ->
      List.iter
        (fun constraints ->
          let all = words (language All_spellings integer constraints) in
          let canonical = words (language Canonical integer constraints) in
          let key wire = Decimal.to_string (Decimal.of_string wire) in
          let values = List.map key canonical in
          assert (
            List.length values
            = List.length (List.sort_uniq String.compare values));
          assert (
            List.sort String.compare values
            = List.sort_uniq String.compare (List.map key all));
          List.iter
            (fun wire ->
              let alternatives =
                List.filter (fun other -> key other = key wire) all
              in
              assert (
                List.for_all
                  (fun other -> String.length wire <= String.length other)
                  alternatives))
            canonical)
        [
          Numeric_constraints.empty;
          Numeric_constraints.decode ""
            [
              ("minimum", `Number "-12.5");
              ("maximum", `Number "23.7");
              ("multipleOf", `Number "0.3");
            ];
        ])
    [ false; true ];
  let dfa = (Regular_language.compile "^(a|bb|cc|ddd)$" 0 None).automaton in
  let values = words dfa in
  let saturation = 8 in
  let capacity = Finite_capacity.compute ~saturation dfa in
  for mask = 0 to (1 lsl List.length values) - 1 do
    let used = Array.make (Array.length capacity.by_length) 0 in
    let remaining =
      List.filteri
        (fun index wire ->
          if mask land (1 lsl index) <> 0 then (
            used.(String.length wire) <- used.(String.length wire) + 1;
            false)
          else true)
        values
      |> List.map String.length |> List.sort compare
    in
    for count = 0 to 4 do
      let rec cheapest n = function
        | _ when n = 0 -> Some Z.zero
        | [] -> None
        | cost :: rest ->
            Option.map (Z.add (Z.of_int cost)) (cheapest (n - 1) rest)
      in
      assert (
        Finite_capacity.minimum_cost capacity ~used_by_length:used ~count
        = cheapest count remaining)
    done
  done;
  (* Saturated bins must remain exact for bounded requests after exclusions. *)
  let dfa = (Regular_language.compile "^[ab]{1,5}$" 0 None).automaton in
  let capacity = Finite_capacity.compute ~saturation:6 dfa in
  let values = words dfa in
  List.iter
    (fun excluded ->
      let used = Array.make (Array.length capacity.by_length) 0 in
      List.iter
        (fun wire -> used.(String.length wire) <- used.(String.length wire) + 1)
        excluded;
      let remaining =
        List.filter (fun wire -> not (List.mem wire excluded)) values
        |> List.map String.length |> List.sort compare
      in
      for count = 0 to 3 do
        let expected =
          remaining
          |> List.mapi (fun i n -> if i < count then n else 0)
          |> List.fold_left ( + ) 0
        in
        assert (
          Finite_capacity.minimum_cost capacity ~used_by_length:used ~count
          = Some (Z.of_int expected))
      done)
    [ []; [ "\"a\"" ]; [ "\"a\""; "\"b\""; "\"aa\"" ] ]
