let wire pattern = (Regular_language.compile pattern 0 None).automaton

let () =
  List.iter
    (fun (left, right, expected) ->
      let a = wire left and b = wire right in
      assert (Regular_language.intersects a b = expected);
      assert (Regular_language.intersects b a = expected))
    [
      ("^A[0-9]+$", "^A1$", true);
      ("^A[0-9]+$", "^B[0-9]+$", false);
      ("^[ab]*$", "^$", true);
      ("^a+$", "^b+$", false);
      ("^[ab]+$", "^ba+$", true);
      ("^a{2,4}$", "^a{5,8}$", false);
      ("^a{2,4}$", "^a{4,8}$", true);
    ];
  let unicode, _ =
    Regular_language.compile_expr (Canonical_string.expression ~minimum:0 ~maximum:None)
  in
  assert (Regular_language.intersects unicode (wire "^A[0-9]+$"));
  let empty_only, _ =
    Regular_language.compile_expr (Canonical_string.expression ~minimum:0 ~maximum:(Some 0))
  in
  assert (not (Regular_language.intersects empty_only (wire "^a+$")));
  (* Finite singleton products exhaustively agree with string equality. *)
  List.iter
    (fun a -> List.iter
       (fun b -> assert (Regular_language.intersects (wire ("^" ^ a ^ "$"))
                          (wire ("^" ^ b ^ "$")) = (a = b)))
       [ ""; "a"; "b"; "aa"; "ab"; "ba"; "bb" ])
    [ ""; "a"; "b"; "aa"; "ab"; "ba"; "bb" ]


let () =
  (* Distinct residual lengths must stay distinct even with identical long
     dead-transition prefixes. No timing assertion: check the language. *)
  let length = 2048 in
  let transitions = Array.init (length + 1) (fun state ->
      let row = Array.make 128 (-1) in
      if state < length then row.(Char.code 'a') <- state + 1;
      row) in
  let accepting = Array.init (length + 1) (( = ) length) in
  let reduced = Regular_language.minimize_acyclic { transitions; accepting } in
  assert (Array.length reduced.transitions = length + 1);
  let state = ref 0 in
  for _ = 1 to length do
    assert (not reduced.accepting.(!state));
    state := reduced.transitions.(!state).(Char.code 'a')
  done;
  assert reduced.accepting.(!state);
  assert (reduced.transitions.(!state).(Char.code 'a') = -1)

let () =
  (* Predicate-equivalent scalars may share a decoded transition, but distinct
     class membership and word boundaries must not be merged. *)
  let check pattern lo hi cases =
    let plan = Regular_language.compile pattern lo hi in
    List.iter (fun (value, expected) ->
      assert (Regular_language.accepts_plan plan value = expected)) cases
  in
  check "^[\\u4e00-\\u9fa5a-zA-Z0-9][\\u4e00-\\u9fa5a-zA-Z0-9\\s_\\-~#@]+$" 0 None
    ["中a", true; "龥_", true; "a中", true; "a\n", true;
     "_a", false; "中", false; "中😀", false; "龦a", false];
  check "^[ab][bc]$" 0 None
    ["ab", true; "ac", true; "bb", true; "bc", true;
     "aa", false; "ba", false; "cc", false];
  check "^\\b[ab_]+\\b$" 0 None
    ["a_b", true; "_", true; " a", false; "中", false];
  check "^(?:\\S+\\s+){0,2}\\S+$" 1 (Some 8)
    ["a", true; "a b c", true; "中\t😀", true;
     "a b c d", false; "a ", false; " a", false; "abcdefghi", false];
  (* Exhaustive finite comparison, including overlaps and decoded length. *)
  let alphabet = ["a"; "b"; "c"; "中"; " "; "\n"] in
  let plan = Regular_language.compile "^[ab中][bc中]$" 2 (Some 2) in
  List.iter (fun x -> List.iter (fun y ->
    assert (Regular_language.accepts_plan plan (x ^ y) =
      (List.mem x ["a"; "b"; "中"] && List.mem y ["b"; "c"; "中"]))) alphabet) alphabet

let () =
  (* Repeated transition runs are common in Unicode byte classes. Distinct
     suffix lengths must remain distinct when every byte has the same target. *)
  let length = 1024 in
  let dfa = Regular_language.{
    transitions = Array.init (length + 1) (fun state ->
      Array.make 256 (if state = length then -1 else state + 1));
    accepting = Array.init (length + 1) (( = ) length)
  } in
  let reduced = Regular_language.minimize_acyclic dfa in
  assert (Array.length reduced.transitions = length + 1);
  let state = ref 0 in
  for i = 0 to length - 1 do
    assert (not reduced.accepting.(!state));
    state := reduced.transitions.(!state).(i mod 256)
  done;
  assert reduced.accepting.(!state)

let () =
  let ascii = Regular_language.compile "^[ab]+$" 0 None in
  assert (Array.length ascii.automaton.transitions.(0) = 128);
  let unicode = Regular_language.compile "^\\S+$" 0 None in
  assert (Array.length unicode.automaton.transitions.(0) = 256)
