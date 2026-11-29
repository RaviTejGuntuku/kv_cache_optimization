open Diagnostic
(** JSON boundary helpers; removed from lowering as typed schema decoding lands.
*)

let obj xs = `Assoc xs
let int n = `Int n
let get key xs = List.assoc_opt key xs

let annotations =
  [
    "title";
    "description";
    "$comment";
    "default";
    "examples";
    "readOnly";
    "writeOnly";
    "deprecated";
    "format";
    "contentEncoding";
    "contentMediaType";
    "contentSchema";
    "self";
  ]

(* Complete standard keyword names stay visible to lowering, including those
   whose constructors are not implemented. Only unknown extension names are
   annotations; they must never be mistaken for unsupported standard assertions. *)
let known_keyword name =
  List.mem name annotations
  || List.mem name
       [
         "$schema";
         "$id";
         "$ref";
         "$anchor";
         "$dynamicRef";
         "$dynamicAnchor";
         "$vocabulary";
         "$defs";
         "prefixItems";
         "items";
         "contains";
         "additionalProperties";
         "properties";
         "patternProperties";
         "dependentSchemas";
         "propertyNames";
         "if";
         "then";
         "else";
         "allOf";
         "anyOf";
         "oneOf";
         "not";
         "unevaluatedItems";
         "unevaluatedProperties";
         "type";
         "const";
         "enum";
         "multipleOf";
         "maximum";
         "exclusiveMaximum";
         "minimum";
         "exclusiveMinimum";
         "maxLength";
         "minLength";
         "pattern";
         "maxItems";
         "minItems";
         "uniqueItems";
         "maxContains";
         "minContains";
         "maxProperties";
         "minProperties";
         "required";
         "dependentRequired";
         "contentEncoding";
         "contentMediaType";
         "contentSchema";
         (* Definitions remain reference metadata. Legacy assertion names such as
            additionalItems/dependencies have no assertion meaning after a
            schema has entered the 2020-12 lowering path. Legacy adapters
            translate them before this boundary when an older dialect is used. *)
         "definitions";
         "$recursiveRef";
         "$recursiveAnchor";
       ]

let escape s =
  String.concat "~1"
    (String.split_on_char '/' (String.concat "~0" (String.split_on_char '~' s)))

let bytes v =
  String.length
    (match v with
    | `String text -> Json.canonical_string text
    | _ -> Json.to_string v)

let is_scalar = function `String _ | `Bool _ | `Null -> true | _ -> false

let fields path = function
  | `Assoc xs -> xs
  | _ -> fail Invalid_schema path "Expected object schema"

let unique path xs =
  let names = List.map fst xs in
  if List.length names <> List.length (List.sort_uniq String.compare names) then
    fail Invalid_schema path "Duplicate schema member"

let names path = function
  | `List xs ->
      let result =
        List.map
          (function
            | `String s -> s
            | _ -> fail Invalid_schema path "Expected string name")
          xs
      in
      if
        List.length result <> List.length (List.sort_uniq String.compare result)
      then fail Invalid_schema path "Duplicate required name";
      result
  | _ -> fail Invalid_schema path "Expected name array"

let chars path s =
  Uutf.String.fold_utf_8
    (fun n _ -> function
      | `Uchar _ -> n + 1
      | `Malformed _ -> fail Invalid_schema path "Invalid UTF-8 string")
    0 s

let length_bound path key xs default =
  match get key xs with
  | None -> default
  | Some (`Int n) when n >= 0 -> n
  | _ -> fail Invalid_schema (path ^ "/" ^ key) "Expected nonnegative integer"

(* Vocabulary declarations describe schema dialects, not instance assertions.
   Recognize the standard annotation-format dialect only; required extensions
   must not be silently interpreted using the ordinary 2020-12 constructors. *)
let vocabulary path entries =
  match get "$vocabulary" entries with
  | None -> ()
  | Some value ->
      let at = path ^ "/$vocabulary" in
      let declarations = fields at value in
      unique at declarations;
      let standard name =
        List.mem name
          (List.map (( ^ ) "https://json-schema.org/draft/2020-12/vocab/")
             [ "core"; "applicator"; "unevaluated"; "validation";
               "meta-data"; "format-annotation"; "content" ])
      in
      List.iter (fun (name, required) ->
          if Uri.scheme (Uri.of_string name) = None then
            fail Invalid_schema at "Vocabulary names must be absolute URIs";
          match required with
          | `Bool true when not (standard name) ->
              fail Unsupported_feature at ("Required vocabulary is unsupported: " ^ name)
          | `Bool _ -> ()
          | _ -> fail Invalid_schema at "Vocabulary requirements must be booleans")
        declarations
