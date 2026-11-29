(* Independent arbitrary-precision, byte-by-byte oracle. No saturation occurs
   inside this recurrence; only its final accepted counts are capped. *)
let exact_counts (dfa : Regular_language.dfa) maximum =
  let current = ref (Array.make (Array.length dfa.transitions) Z.zero) in
  !current.(0) <- Z.one;
  Array.init (maximum + 1) (fun _ ->
      let accepted = ref Z.zero in
      Array.iteri
        (fun state count ->
          if dfa.accepting.(state) then accepted := Z.add !accepted count)
        !current;
      let next = Array.make (Array.length !current) Z.zero in
      Array.iteri
        (fun state count ->
          Array.iter
            (fun target ->
              if target >= 0 then next.(target) <- Z.add next.(target) count)
            dfa.transitions.(state))
        !current;
      current := next;
      !accepted)

let check dfa limit =
  let maximum =
    match Regular_language.maximum_bytes dfa with
    | None -> limit
    | Some n -> min n limit
  in
  let expected = exact_counts dfa maximum in
  let original = Array.map Array.copy dfa.Regular_language.transitions in
  List.iter
    (fun saturation ->
      let actual = Finite_capacity.compute ~max_bytes:limit ~saturation dfa in
      assert (Array.length actual.by_length = Array.length expected);
      Array.iteri
        (fun length count ->
          let capped = Z.min (Z.of_int saturation) count |> Z.to_int in
          assert (actual.by_length.(length) = capped))
        expected;
      assert (dfa.transitions = original))
    [ 1; 2; 7; 128; 65536; max_int ]

let () =
  (* 256 parallel byte edges, including counts large enough to overflow int
     before saturation if the multiplication guard is wrong. *)
  check
    { Regular_language.transitions = [| Array.make 256 0 |];
      accepting = [| true |] }
    16;
  (* A dead branch and several labels converging into an accepting state. *)
  let row = Array.make 256 (-1) in
  row.(0) <- 1; row.(1) <- 1; row.(255) <- 2;
  check
    { Regular_language.transitions =
        [| row; Array.make 256 (-1); Array.make 256 2 |];
      accepting = [| true; true; false |] }
    12;
  let random = Random.State.make [| 2026; 1127 |] in
  for _ = 1 to 60 do
    let states = 1 + Random.State.int random 8 in
    let transitions =
      Array.init states (fun _ ->
          Array.init 256 (fun _ -> Random.State.int random (states + 2) - 2)
          |> Array.map (fun target -> max (-1) target))
    in
    let accepting = Array.init states (fun _ -> Random.State.bool random) in
    accepting.(0) <- true;
    check { Regular_language.transitions; accepting } 12
  done;
  List.iter
    (fun pattern ->
      let compiled = Regular_language.compile pattern 0 None in
      check compiled.automaton 20)
    [ "^[a-z]*$"; "^(a|bb|ccc){0,4}$"; "^[é😀]{1,3}$";
      "^[\\x00-\\x1f]*$"; "^(ab|ac|ad)+$" ];
  print_endline "capacity multiplicities: exact counts and saturation verified"
