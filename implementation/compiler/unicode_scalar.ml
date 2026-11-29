type byte_range = int * int
type path = byte_range list

let bytes text = List.init (String.length text) (fun i -> Char.code text.[i])

let utf8 code =
  let buffer = Buffer.create 4 in
  Uutf.Buffer.add_utf_8 buffer (Uchar.of_int code);
  bytes (Buffer.contents buffer)

(* Same-width UTF-8 ranges are lexicographically ordered. Continuation bytes
   occupy 80..BF; boundary branches retain the exact low/high suffixes. *)
let rec interval low high =
  match (low, high) with
  | [], [] -> [ [] ]
  | a :: xs, b :: ys when a = b ->
      List.map (fun tail -> (a, a) :: tail) (interval xs ys)
  | a :: xs, b :: ys ->
      let suffix n value = List.init n (fun _ -> value) in
      let lower =
        List.map
          (fun tail -> (a, a) :: tail)
          (interval xs (suffix (List.length xs) 0xbf))
      in
      let middle =
        if a + 1 < b then
          [
            [ (a + 1, b - 1) ]
            @ List.init (List.length xs) (fun _ -> (0x80, 0xbf));
          ]
        else []
      in
      let upper =
        List.map
          (fun tail -> (b, b) :: tail)
          (interval (suffix (List.length ys) 0x80) ys)
      in
      lower @ middle @ upper
  | _ -> invalid_arg "Mismatched UTF-8 widths"

let except excluded =
  let excluded = List.sort_uniq Int.compare excluded in
  let ascii =
    List.init 128 Fun.id
    |> List.filter_map (fun code ->
        if List.mem code excluded then None
        else
          let quoted = Json.canonical_string (String.make 1 (Char.chr code)) in
          Some
            (bytes (String.sub quoted 1 (String.length quoted - 2))
            |> List.map (fun byte -> (byte, byte))))
  in
  let ranges =
    [ (0x80, 0x7ff); (0x800, 0xd7ff); (0xe000, 0xffff); (0x10000, 0x10ffff) ]
  in
  let unicode =
    List.concat_map
      (fun (low, high) ->
        let current = ref low and pieces = ref [] in
        let add stop =
          if !current <= stop then
            pieces := interval (utf8 !current) (utf8 stop) :: !pieces
        in
        List.iter
          (fun code ->
            if code >= low && code <= high then (
              add (code - 1);
              current := code + 1))
          excluded;
        add high;
        List.concat (List.rev !pieces))
      ranges
  in
  ascii @ unicode

(* Group consecutive scalar codes within UTF-8 widths; never enumerate their
   individual wire spellings. ASCII still needs JSON escaping. *)
let included codes =
  let codes = List.sort_uniq Int.compare codes in
  let ascii, unicode = List.partition (fun c -> c < 128) codes in
  let ascii = List.map (fun c ->
    let quoted = Json.canonical_string (String.make 1 (Char.chr c)) in
    bytes (String.sub quoted 1 (String.length quoted - 2))
    |> List.map (fun b -> b, b)) ascii in
  let width c = if c < 0x800 then 2 else if c < 0x10000 then 3 else 4 in
  let rec groups low high acc = function
    | c :: rest when c = high + 1 && width c = width low -> groups low c acc rest
    | rest ->
        let acc = interval (utf8 low) (utf8 high) :: acc in
        match rest with [] -> List.concat (List.rev acc)
        | c :: tail -> groups c c acc tail
  in
  ascii @ match unicode with [] -> [] | c :: rest -> groups c c [] rest
