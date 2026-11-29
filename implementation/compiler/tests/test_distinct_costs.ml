let capacity lengths =
  match lengths with
  | [] -> None
  | _ ->
      let words =
        List.mapi
          (fun i length ->
            Regular_language.Seq
              (List.init length (fun _ -> Regular_language.Chars [ 33 + i ])))
          lengths
      in
      let dfa, _ = Regular_language.compile_expr (Regular_language.Alt words) in
      Some (Finite_capacity.compute ~saturation:12 dfa)

let prefix lengths count =
  let rec sum count acc = function
    | _ when count = 0 -> Some acc
    | [] -> None
    | length :: rest -> sum (count - 1) (acc + length) rest
  in
  sum count 0 (List.sort Int.compare lengths)

let oracle matching other low high count budget =
  let costs =
    List.init (count + 1) Fun.id
    |> List.filter_map (fun matches ->
        if matches < low || matches > high then None
        else
          match (prefix matching matches, prefix other (count - matches)) with
          | Some a, Some b ->
              let cost = 2 + max 0 (count - 1) + a + b in
              if cost <= budget then Some cost else None
          | _ -> None)
  in
  match costs with
  | [] -> None
  | first :: rest -> Some (List.fold_left min first rest)

let () =
  let domains =
    [ []; [ 1 ]; [ 1; 1 ]; [ 1; 2 ]; [ 2; 2; 5 ]; [ 1; 1; 2; 4 ] ]
  in
  List.iter
    (fun matching ->
      List.iter
        (fun other ->
          let m = capacity matching and u = capacity other in
          for low = 0 to 4 do
            for high = 0 to 4 do
              for budget = 0 to 25 do
                let actual =
                  Distinct_costs.compile ~max_items:6 ~max_bytes:budget
                    ~min_contains:low ~max_contains:high ~matching:m ~other:u
                in
                Array.iteri
                  (fun count cost ->
                    let expected =
                      oracle matching other low high count budget
                    in
                    if cost <> expected then
                      failwith
                        (Printf.sprintf
                           "Wrong distinct partition cost: low=%d high=%d \
                            count=%d budget=%d"
                           low high count budget))
                  actual.cost_by_count
              done
            done
          done)
        domains)
    domains;
  (* The planner computes minimum costs; a tied partition count is not a
     semantic choice. Both assignments still have the same feasible cost. *)
  let equal = capacity [ 1; 1 ] in
  let plan =
    Distinct_costs.compile ~max_items:3 ~max_bytes:20 ~min_contains:0
      ~max_contains:3 ~matching:equal ~other:equal
  in
  assert (plan.cost_by_count.(2) = Some 5);
  assert (plan.matching_prefix.(2) = 2 && plan.other_prefix.(2) = 2);
  let insufficient =
    let dfa, _ = Regular_language.compile_expr (Chars [ 97; 98 ]) in
    Finite_capacity.compute ~saturation:1 dfa
  in
  assert (
    try
      ignore
        (Distinct_costs.compile ~max_items:2 ~max_bytes:20 ~min_contains:0
           ~max_contains:2 ~matching:(Some insufficient) ~other:None);
      false
    with Invalid_argument _ -> true)
