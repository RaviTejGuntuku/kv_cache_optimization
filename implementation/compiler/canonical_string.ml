open Regular_language

let literal text =
  Seq (List.init (String.length text) (fun i -> Chars [ Char.code text.[i] ]))

let range first last = Chars (List.init (last - first + 1) (( + ) first))
let byte value = Chars [ value ]

(* Exactly one JSON wire per Unicode scalar: raw well-formed UTF-8, short
   escapes where available, and lowercase \u00xx for other ASCII controls.
   Each alternative represents one decoded character, including four-byte UTF-8. *)
let character =
  let continuation = range 0x80 0xbf in
  let controls =
    List.init 32 (fun code ->
        let text = Json.canonical_string (String.make 1 (Char.chr code)) in
        literal (String.sub text 1 (String.length text - 2)))
  in
  Alt
    (controls
    @ [
        range 0x20 0x21;
        range 0x23 0x5b;
        range 0x5d 0x7f;
        literal "\\\"";
        literal "\\\\";
        Seq [ range 0xc2 0xdf; continuation ];
        Seq [ byte 0xe0; range 0xa0 0xbf; continuation ];
        Seq [ range 0xe1 0xec; continuation; continuation ];
        Seq [ byte 0xed; range 0x80 0x9f; continuation ];
        Seq [ range 0xee 0xef; continuation; continuation ];
        Seq [ byte 0xf0; range 0x90 0xbf; continuation; continuation ];
        Seq [ range 0xf1 0xf3; continuation; continuation; continuation ];
        Seq [ byte 0xf4; range 0x80 0x8f; continuation; continuation ];
      ])

let expression ~minimum ~maximum =
  if
    minimum < 0
    || match maximum with Some upper -> upper < minimum | None -> false
  then invalid_arg "Invalid canonical string length bounds";
  Seq [ literal "\""; Repeat (character, minimum, maximum); literal "\"" ]
