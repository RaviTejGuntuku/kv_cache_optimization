let rec power10 n = if n = 0 then 1 else 10 * power10 (n - 1)
let decimal = Decimal.of_string
let equal a b = assert (Decimal.compare (decimal a) (decimal b) = 0)
let less a b = assert (Decimal.compare (decimal a) (decimal b) < 0)

let multiple a b expected =
  assert (Decimal.is_multiple (decimal a) (decimal b) = expected)

let () =
  List.iter
    (fun (a, b) -> equal a b)
    [
      ("0", "-0e999999999999999999999");
      ("1.2300", "123e-2");
      ("100", "1e2");
      ("0.3", "3e-1");
    ];
  List.iter
    (fun (a, b) -> less a b)
    [
      ("-2", "-1.999");
      ("0.099999", "0.1");
      ("999999999999999999999999", "1000000000000000000000000");
      ("1e999999999999999999999", "2e999999999999999999999");
      ("1e-999999999999999999999", "1e-999999999999999999998");
    ];
  List.iter
    (fun (a, b, result) -> multiple a b result)
    [
      ("0.3", "0.1", true);
      ("0.30000000000000000001", "0.1", false);
      ("-0.25", "0.05", true);
      ("0", "0.03", true);
      ("1", "0.03", false);
      ("1e99999999999999999999", "0.125", true);
      ("1e99999999999999999999", "0.03", false);
      ("0.01", "0.1", false);
    ];
  List.iter
    (fun value -> assert (Decimal.is_integer (decimal value)))
    [ "1.00"; "1e999999999999999999"; "-0.000" ];
  List.iter
    (fun value -> assert (not (Decimal.is_integer (decimal value))))
    [ "0.1"; "1e-999999999999999" ];
  List.iter
    (fun value ->
      match decimal value with
      | _ -> failwith ("Accepted invalid number: " ^ value)
      | exception Invalid_argument _ -> ())
    [
      "";
      "+1";
      "01";
      "1.";
      ".1";
      "1e";
      "1e+";
      "NaN";
      "Infinity";
      " 1";
      "1 ";
      "--1";
    ];
  (* Exhaustive rational oracle on small scaled integers. *)
  for numerator = -50 to 50 do
    for denominator = 1 to 20 do
      for scale = -3 to 3 do
        let value =
          decimal (string_of_int numerator ^ "e" ^ string_of_int scale)
        in
        let divisor = decimal (string_of_int denominator ^ "e-2") in
        let power = scale + 2 in
        let n, d =
          if power >= 0 then (numerator * power10 power, denominator)
          else (numerator, denominator * power10 (-power))
        in
        assert (Decimal.is_multiple value divisor = (n mod d = 0));
        assert (Int.compare (Decimal.compare value divisor) 0 = Int.compare n d)
      done
    done
  done

let () =
  let constraints text =
    match Json.from_string text with
    | `Assoc fields -> Numeric_constraints.decode "#" fields
    | _ -> assert false
  in
  let range = constraints {|{"minimum":0,"maximum":1,"multipleOf":0.01}|} in
  List.iter
    (fun value ->
      assert (Numeric_constraints.accepts ~integer:false range (decimal value)))
    [ "0"; "0.3"; "1.00" ];
  List.iter
    (fun value ->
      assert (
        not (Numeric_constraints.accepts ~integer:false range (decimal value))))
    [ "-0.01"; "1.01"; "0.30000000000000000001" ];
  assert (not (Numeric_constraints.accepts ~integer:true range (decimal "0.3")));
  assert (
    Numeric_constraints.interval_empty
      (constraints {|{"minimum":0.10000000000000000001,"maximum":0.1}|}));
  assert (
    Numeric_constraints.interval_empty
      (constraints {|{"minimum":1,"exclusiveMaximum":1}|}));
  assert (
    not
      (Numeric_constraints.interval_empty
         (constraints {|{"minimum":1,"maximum":1}|})))

let () =
  List.iter
    (fun (a, b, expected) ->
      assert
        (Decimal.compare
           (Decimal.least_common_multiple (decimal a) (decimal b))
           (decimal expected) = 0))
    [ ("0.2", "0.3", "0.6"); ("0.25", "0.2", "1");
      ("1e100000000000000000000", "2", "1e100000000000000000000");
      ("3e-100000000000000000000", "0.2", "0.6") ];
  let divisors = List.map decimal [ "0.2"; "0.3"; "0.25"; "0.06"; "1.2"; "7"; "1e3"; "2e-3" ] in
  List.iter
    (fun a -> List.iter
      (fun b ->
        let merged = Decimal.least_common_multiple a b in
        for n = -1000 to 1000 do
          let value = decimal (string_of_int n ^ "e-3") in
          assert
            (Decimal.is_multiple value merged =
             (Decimal.is_multiple value a && Decimal.is_multiple value b))
        done)
      divisors)
    divisors
