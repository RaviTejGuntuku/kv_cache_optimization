type t =
  [ `Null
  | `Bool of bool
  | `Int of int
  | `Number of string
  | `String of string
  | `Int_array of int array
  | `List of t list
  | `Assoc of (string * t) list ]
(** JSON boundary with exact numeric lexemes. Never round a schema through
    float. *)

let number text =
  (try ignore (Decimal.of_string text)
   with Invalid_argument message -> raise (Yojson.Json_error message));
  `Number text

let rec of_raw : Yojson.Raw.t -> t = function
  | `Null -> `Null
  | `Bool value -> `Bool value
  | `Intlit text -> (
      try `Int (int_of_string text) with Failure _ -> number text)
  | `Floatlit text -> number text
  | `Stringlit text -> (
      match Yojson.Basic.from_string text with
      | `String value -> `String value
      | _ -> assert false)
  | `List values -> `List (List.map of_raw values)
  | `Assoc fields ->
      `Assoc (List.map (fun (name, value) -> (name, of_raw value)) fields)

let from_file path = of_raw (Yojson.Raw.from_file path)
let from_string text = of_raw (Yojson.Raw.from_string text)
let to_string value =
  (* Serialize directly: converting a large DFA artifact to a second Yojson tree
     duplicates every transition and its numeric spelling before writing. *)
  let buffer = Buffer.create 1024 in
  let rec write = function
    | `Null -> Buffer.add_string buffer "null"
    | `Bool value -> Buffer.add_string buffer (if value then "true" else "false")
    | `Int value -> Buffer.add_string buffer (string_of_int value)
    | `Number text -> Buffer.add_string buffer text
    | `String text -> Buffer.add_string buffer (Yojson.Basic.to_string (`String text))
    | `Int_array values ->
        Buffer.add_char buffer '[';
        Array.iteri (fun i value ->
          if i > 0 then Buffer.add_char buffer ',';
          Buffer.add_string buffer (string_of_int value)) values;
        Buffer.add_char buffer ']'
    | `List values ->
        Buffer.add_char buffer '[';
        separated write values;
        Buffer.add_char buffer ']'
    | `Assoc fields ->
        Buffer.add_char buffer '{';
        separated (fun (name, value) -> write (`String name);
          Buffer.add_char buffer ':'; write value) fields;
        Buffer.add_char buffer '}'
  and separated : 'a. ('a -> unit) -> 'a list -> unit = fun emit values ->
    match values with [] -> () | first :: rest ->
      emit first; List.iter (fun value -> Buffer.add_char buffer ','; emit value) rest
  in
  write value; Buffer.contents buffer

module Util = struct
  exception Type_error of string * t

  let to_list = function
    | `List values -> values
    | `Int_array values -> Array.to_list (Array.map (fun n -> `Int n) values)
    | value -> raise (Type_error ("Expected array", value))
end

let canonical_string value =
  let buffer = Buffer.create (String.length value + 2) in
  Buffer.add_char buffer '"';
  String.iter
    (fun character ->
      match character with
      | '"' -> Buffer.add_string buffer "\\\""
      | '\\' -> Buffer.add_string buffer "\\\\"
      | '\b' -> Buffer.add_string buffer "\\b"
      | '\t' -> Buffer.add_string buffer "\\t"
      | '\n' -> Buffer.add_string buffer "\\n"
      | '\012' -> Buffer.add_string buffer "\\f"
      | '\r' -> Buffer.add_string buffer "\\r"
      | c when Char.code c < 0x20 ->
          Buffer.add_string buffer (Printf.sprintf "\\u%04x" (Char.code c))
      | c -> Buffer.add_char buffer c)
    value;
  Buffer.add_char buffer '"';
  Buffer.contents buffer
