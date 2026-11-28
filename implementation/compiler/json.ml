type t =
  [ `Null
  | `Bool of bool
  | `Int of int
  | `Number of string
  | `String of string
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

let rec to_raw : t -> Yojson.Raw.t = function
  | `Null -> `Null
  | `Bool value -> `Bool value
  | `Int value -> `Intlit (string_of_int value)
  | `Number text -> `Floatlit text
  | `String value -> `Stringlit (Yojson.Basic.to_string (`String value))
  | `List values -> `List (List.map to_raw values)
  | `Assoc fields ->
      `Assoc (List.map (fun (name, value) -> (name, to_raw value)) fields)

let from_file path = of_raw (Yojson.Raw.from_file path)
let from_string text = of_raw (Yojson.Raw.from_string text)
let to_string value = Yojson.Raw.to_string (to_raw value)

module Util = struct
  exception Type_error of string * t

  let to_list = function
    | `List values -> values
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
