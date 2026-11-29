let value text = Literal_value.of_json "#" (Json.from_string text)

let () =
  List.iter
    (fun (input, expected) ->
      let actual = Literal_value.wire (value input) in
      assert (actual = expected);
      assert (Literal_value.equal (value actual) (value input)))
    [
      ("1.00", "1");
      ("1e0", "1");
      ("-0.00", "0");
      ("1200", "1200");
      ("1000", "1e3");
      ("0.0012", "12e-4");
      ("1.2", "1.2");
      ("9007199254740993", "9007199254740993");
      ("1e1000000000000000000000000", "1e1000000000000000000000000");
      ("{\"b\":[1.0,true],\"a\":null}", "{\"a\":null,\"b\":[1,true]}");
    ];
  assert (
    Literal_value.equal
      (value "{\"a\":1,\"b\":2}")
      (value "{\"b\":2e0,\"a\":1.00}"));
  assert (not (Literal_value.equal (value "true") (value "1")));
  assert (not (Literal_value.equal (value "[1,2]") (value "[2,1]")));
  assert (
    not
      (Literal_value.equal (value "9007199254740993") (value "9007199254740992")));
  let profile =
    Numeric_profile.decode
      (Json.from_string
         {|{"significant_digits":2,"min_order":-2,"max_order":3}|})
  in
  List.iter
    (fun text -> assert (Literal_value.within_profile profile (value text)))
    [ "0"; "1000"; "0.01"; "[1.2,{\"v\":9900}]" ];
  List.iter
    (fun text ->
      assert (not (Literal_value.within_profile profile (value text))))
    [ "10000"; "0.001"; "1.23"; "{\"v\":123}" ];
  try
    ignore (value "{\"x\":1,\"x\":2}");
    assert false
  with Diagnostic.Failure_code (Invalid_schema, _, _) -> ()
