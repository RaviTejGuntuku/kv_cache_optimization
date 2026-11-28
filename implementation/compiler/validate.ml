open Diagnostic
open Schema_json

(* Scope checks operate only on schema locations, never instance-valued annotations. *)
let has_lookaround pattern =
  let rec scan i escaped in_class =
    if i >= String.length pattern then false
    else if escaped then scan (i + 1) false in_class
    else
      match pattern.[i] with
      | '\\' -> scan (i + 1) true in_class
      | '[' when not in_class -> scan (i + 1) false true
      | ']' when in_class -> scan (i + 1) false false
      | '('
        when (not in_class)
             && i + 2 < String.length pattern
             && pattern.[i + 1] = '?'
             && List.mem pattern.[i + 2] [ '='; '!'; '<' ] ->
          true
      | _ -> scan (i + 1) false in_class
  in
  scan 0 false false

let rec record_contains_array = function
  | `Assoc xs -> (
      let array_type =
        match get "type" xs with
        | Some (`String "array") -> true
        | Some (`List ts) -> List.mem (`String "array") ts
        | _ -> false
      in
      array_type
      ||
      match get "properties" xs with
      | Some (`Assoc ps) ->
          List.exists (fun (_, v) -> record_contains_array v) ps
      | _ -> false)
  | _ -> false

(* Validate schema positions before constructor selection. A property named
   "items" is data here, not the items keyword; const/default payloads are opaque. *)
let rec structure ?(legacy = false) path schema =
  match schema with
  | `Bool _ -> ()
  | `Assoc xs ->
      unique path xs;
      vocabulary path xs;
      if List.mem_assoc "$dynamicRef" xs || List.mem_assoc "$recursiveRef" xs
      then fail Unsupported_feature path "Dynamic references outside policy";
      (match (get "uniqueItems" xs, get "items" xs) with
      | Some (`Bool true), Some item when record_contains_array item ->
          fail Unsupported_combination path
            "Unique item domains containing arrays are outside the initial \
             policy"
      | _ -> ());
      (match get "pattern" xs with
      | Some (`String p) when has_lookaround p ->
          fail Unsupported_combination (path ^ "/pattern")
            "Lookaround syntax is outside the initial regex adapter"
      | _ -> ());
      (match get "patternProperties" xs with
      | Some (`Assoc ps) ->
          List.iter
            (fun (p, _) ->
              if has_lookaround p then
                fail Unsupported_combination
                  (path ^ "/patternProperties")
                  "Lookaround syntax is outside the initial regex adapter")
            ps
      | _ -> ());
      List.iter
        (fun (key, value) ->
          let at = path ^ "/" ^ escape key in
          if
            List.mem key
              [
                "properties";
                "patternProperties";
                "$defs";
                "definitions";
                "dependentSchemas";
              ]
          then (
            let children = fields at value in
            unique at children;
            List.iter
              (fun (name, child) ->
                structure ~legacy (at ^ "/" ^ escape name) child)
              children)
          else if
            List.mem key
              [
                "items";
                "additionalProperties";
                "unevaluatedProperties";
                "unevaluatedItems";
                "contains";
                "propertyNames";
                "if";
                "then";
                "else";
                "not";
              ]
          then
            match (key, value) with
            | "items", `List children when legacy ->
                List.iteri
                  (fun i child ->
                    structure ~legacy (at ^ "/" ^ string_of_int i) child)
                  children
            | _ -> structure ~legacy at value
          else if List.mem key [ "allOf"; "anyOf"; "oneOf"; "prefixItems" ] then
            match value with
            | `List [] when key <> "prefixItems" || not legacy ->
                fail Invalid_schema at "Expected nonempty array of schemas"
            | `List children ->
                List.iteri
                  (fun i child ->
                    structure ~legacy (at ^ "/" ^ string_of_int i) child)
                  children
            | _ -> fail Invalid_schema at "Expected array of schemas"
          else if
            List.mem key
              [
                "minLength";
                "maxLength";
                "minItems";
                "maxItems";
                "minContains";
                "maxContains";
                "minProperties";
                "maxProperties";
              ]
          then ignore (length_bound path key xs 0)
          else if key = "uniqueItems" then
            match value with
            | `Bool _ -> ()
            | _ -> fail Invalid_schema at "uniqueItems must be boolean"
          else if key = "format" then
            (match value with
            | `String _ -> ()
            | _ -> fail Invalid_schema at "format must be a string")
          else if key = "required" then ignore (names at value)
          else if key = "$ref" then
            match value with
            | `String _ -> ()
            | _ -> fail Invalid_schema at "Reference must be a string"
          else ())
        xs
  | _ -> fail Invalid_schema path "Expected object or boolean schema"
