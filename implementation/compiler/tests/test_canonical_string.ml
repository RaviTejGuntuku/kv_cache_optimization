let accepts (dfa : Regular_language.dfa) wire =
  let state = ref 0 in
  String.iter
    (fun c ->
      if !state >= 0 then
        let byte = Char.code c in
        state :=
          if byte < Array.length dfa.transitions.(!state) then
            dfa.transitions.(!state).(byte)
          else -1)
    wire;
  !state >= 0 && dfa.accepting.(!state)

let compile minimum maximum =
  Canonical_string.expression ~minimum ~maximum
  |> Regular_language.compile_expr |> fst

let () =
  let unbounded = compile 0 None and one = compile 1 (Some 1) in
  let points =
    List.init 128 Fun.id
    @ [ 0x80; 0x7ff; 0x800; 0xd7ff; 0xe000; 0xffff; 0x10000; 0x10ffff ]
  in
  List.iter
    (fun point ->
      let buffer = Buffer.create 4 in
      Uutf.Buffer.add_utf_8 buffer (Uchar.of_int point);
      let value = Buffer.contents buffer in
      let wire = Json.canonical_string value in
      if not (accepts one wire) then
        failwith (Printf.sprintf "Rejected U+%04x: %S" point wire);
      assert (accepts unbounded (Json.canonical_string (value ^ value)));
      assert (not (accepts one (Json.canonical_string (value ^ value)))))
    points;
  assert (accepts unbounded "\"\"");
  assert (not (accepts one "\"\""));
  List.iter
    (fun wire -> assert (not (accepts unbounded wire)))
    [
      "\"\\u0061\"";
      "\"\\/\"";
      "\"\\u000a\"";
      "\"\\ud800\"";
      "\"\192\128\"";
      "\"\237\160\128\"";
      "\"\244\144\128\128\"";
      "\"\240\128\128\128\"";
      "\"\128\"";
      "\"\000\"";
    ];
  let bounded = compile 1 (Some 2) in
  assert (Regular_language.maximum_bytes bounded = Some 14);
  let unbounded_minimum = compile 2 None in
  assert (Regular_language.maximum_bytes unbounded_minimum = None);
  assert (not (accepts unbounded_minimum "\"a\""));
  assert (accepts unbounded_minimum "\"ab\"")
