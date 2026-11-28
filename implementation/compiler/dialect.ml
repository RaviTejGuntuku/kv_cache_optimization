open Diagnostic
open Schema_json

(* This is not a guess about the author's dialect. Every accepted assertion
   has the same validation meaning in Drafts 4/6/7/2019-09/2020-12. References,
   integer types and dialect-sensitive keywords require an explicit version. *)
let portable_unversioned source =
  let unversioned = function
    | "http://json-schema.org/schema" | "http://json-schema.org/schema#"
    | "https://json-schema.org/schema" | "https://json-schema.org/schema#" -> true
    | _ -> false
  in
  let rec check path schema =
    let entries = fields path schema in
    unique path entries;
    List.iter
      (fun (key, value) ->
        let at = path ^ "/" ^ escape key in
        match (key, value) with
        | "$schema", `String uri when path = "#" && unversioned uri -> ()
        | "$id", `String _ when path = "#" -> ()
        | "type", `String ("object" | "array" | "string" | "number" | "boolean" | "null") -> ()
        | "type", `List _ ->
            let types = names at value in
            if types = [] || not (List.for_all (fun kind ->
                List.mem kind [ "object"; "array"; "string"; "number"; "boolean"; "null" ]) types) then
              fail Unsupported_dialect at "Type union needs an explicit dialect"
        | ("properties" | "patternProperties"), _ ->
            let properties = fields at value in
            unique at properties;
            List.iter (fun (name, child) -> check (at ^ "/" ^ escape name) child) properties
        | "required", _ ->
            if names at value = [] then
              fail Unsupported_dialect at "Empty required list needs an explicit dialect"
        | "additionalProperties", `Bool _ -> ()
        | ("additionalProperties" | "items" | "not"), `Assoc _ -> check at value
        | ("allOf" | "anyOf" | "oneOf"), `List (_ :: _ as branches) ->
            List.iteri (fun index branch -> check (at ^ "/" ^ string_of_int index) branch) branches
        | "enum", `List (_ :: _ as values) ->
            let seen = Hashtbl.create (List.length values) in
            List.iter (fun value ->
                let canonical = Literal_value.wire (Literal_value.of_json at value) in
                if Hashtbl.mem seen canonical then
                  fail Unsupported_dialect at "Duplicate enum values need an explicit dialect";
                Hashtbl.add seen canonical ()) values
        | ("minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties" | "maxProperties"), _ ->
            ignore (length_bound path key entries 0)
        | "uniqueItems", `Bool _ -> ()
        | "pattern", `String _ -> ()
        | ("minimum" | "maximum" | "multipleOf"), (`Int _ | `Number _) -> ()
        | ("title" | "description" | "default" | "examples" | "$default" | "x-prompt" | "alias"), _ -> ()
        | _ -> fail Unsupported_dialect at
                 "Unversioned schema exceeds the portable common-assertion fragment; pin its dialect")
      entries
  in
  match source with
  | `Assoc entries -> (
      match get "$schema" entries with
      | Some (`String uri) when unversioned uri ->
          check "#" source;
          obj (("$schema", `String "https://json-schema.org/draft/2020-12/schema")
               :: List.remove_assoc "$schema" entries)
      | _ -> source)
  | _ -> source

let draft7_uri = function
  | "http://json-schema.org/draft-07/schema#"
  | "http://json-schema.org/draft-07/schema" ->
      true
  | _ -> false

let is_draft7 = function
  | `Assoc xs -> (
      match get "$schema" xs with
      | Some (`String uri) -> draft7_uri uri
      | _ -> false)
  | _ -> false

let draft6_uri = function
  | "http://json-schema.org/draft-06/schema#"
  | "http://json-schema.org/draft-06/schema" -> true
  | _ -> false

let is_draft6 = function
  | `Assoc entries -> (
      match get "$schema" entries with
      | Some (`String uri) -> draft6_uri uri
      | _ -> false)
  | _ -> false

type legacy_dialect = Draft6 | Draft7

(* These legacy schema dependencies are exactly presence implications. Keep
   reference-bearing and richer dependencies unsupported until their schema
   locations participate in reference resolution and composition analysis. *)
let presence_dependencies path value =
  let entries = fields path value in
  unique path entries;
  obj
    (List.map
       (fun (trigger, dependency) ->
         let at = path ^ "/" ^ escape trigger in
         let required =
           match dependency with
           | `List _ -> names at dependency
           | `Bool true -> []
           | `Assoc entries
             when List.for_all
                    (fun (key, _) ->
                      List.mem key [ "required"; "title"; "description"; "$comment" ])
                    entries ->
               unique at entries;
               (match get "required" entries with
               | None -> []
               | Some value -> names (at ^ "/required") value)
           | `Assoc _ | `Bool false ->
               fail Unsupported_dialect at
                 "Legacy schema dependency requires a constructor beyond field presence"
           | _ -> fail Invalid_schema at "Expected dependency schema or name array"
         in
         (trigger, `List (List.map (fun name -> `String name) required)))
       entries)

(* Translate positional arrays only after source-dialect reference resolution.
   Tail rules apply after the prefix, not to every item. *)
let legacy_tuple adapt path xs =
  let children = match get "items" xs with
    | Some (`List (_ :: _ as children)) -> children
    | _ -> fail Invalid_schema (path ^ "/items") "Legacy tuple must be nonempty"
  in
  let base = adapt path (obj (List.filter
      (fun (key, _) -> key <> "items" && key <> "additionalItems") xs)) in
  let tail = match get "additionalItems" xs with
    | None -> []
    | Some (`Bool _ as tail) -> [("items", tail)]
    | Some tail -> [("items", adapt (path ^ "/additionalItems") tail)]
  in
  obj (fields path base @ [
      ("prefixItems", `List (List.mapi (fun i child ->
          adapt (path ^ "/items/" ^ string_of_int i) child) children))] @ tail)

let has_legacy_tuple xs = match get "items" xs with Some (`List _) -> true | _ -> false

(* Called after local reference resolution so that schemas reached through JSON
   Pointers into extension containers are checked too. Instance-valued const,
   enum, default and examples payloads are deliberately opaque. *)
let rec shared_legacy dialect path = function
  | `Bool _ as schema -> schema
  | `Assoc xs when has_legacy_tuple xs -> legacy_tuple (shared_legacy dialect) path xs
  | `Assoc xs ->
      obj
        (List.filter_map
           (fun (key, value) ->
             let at = path ^ "/" ^ escape key in
             if key = "additionalItems" then (
               ignore (shared_legacy dialect at value); None)
             else let mapped =
               if key = "$schema" then
                 match value with
                 | `String uri
                   when (match dialect with Draft6 -> draft6_uri uri | Draft7 -> draft7_uri uri) ->
                     `String "https://json-schema.org/draft/2020-12/schema"
                 | _ ->
                     fail Unsupported_dialect at
                       "Mixed dialects outside the legacy compatibility \
                        subset"
               else if
                 (dialect = Draft6 && List.mem key [ "if"; "then"; "else" ])
                 || List.mem key
                   [
                     "prefixItems";
                     "dependentRequired";
                     "dependentSchemas";
                     "unevaluatedProperties";
                     "unevaluatedItems";
                     "minContains";
                     "maxContains";
                     "$vocabulary";
                     "$dynamicRef";
                     "$dynamicAnchor";
                     "$recursiveRef";
                     "$recursiveAnchor";
                     "contentSchema";
                   ]
               then
                 fail Unsupported_dialect at
                   "Keyword requires a separate legacy compatibility rule"
               else if key = "dependencies" then presence_dependencies at value
               else if List.mem key [ "properties"; "patternProperties" ] then
                 obj
                   (List.map
                      (fun (name, child) ->
                        (name, shared_legacy dialect (at ^ "/" ^ escape name) child))
                      (fields at value))
               else if List.mem key [ "allOf"; "anyOf"; "oneOf" ] then
                 match value with
                 | `List children ->
                     `List
                       (List.mapi
                          (fun i child ->
                            shared_legacy dialect (at ^ "/" ^ string_of_int i) child)
                          children)
                 | _ -> fail Invalid_schema at "Expected array of schemas"
               else if
                 List.mem key
                   [
                     "items";
                     "contains";
                     "additionalProperties";
                     "propertyNames";
                     "if";
                     "then";
                     "else";
                     "not";
                   ]
               then
                 match value with
                 | `List _ ->
                     fail Unsupported_dialect at
                       "Legacy tuple items require a separate compatibility \
                        rule"
                 | _ -> shared_legacy dialect at value
               else value
             in
             Some ((if key = "dependencies" then "dependentRequired" else key), mapped))
           xs)
  | _ -> fail Invalid_schema path "Expected schema object or boolean"

let shared_draft7 = shared_legacy Draft7
let shared_draft6 = shared_legacy Draft6

let draft2019_uri = function
  | "https://json-schema.org/draft/2019-09/schema"
  | "https://json-schema.org/draft/2019-09/schema#" -> true
  | _ -> false

let is_draft2019 = function
  | `Assoc entries -> (
      match get "$schema" entries with
      | Some (`String uri) -> draft2019_uri uri
      | _ -> false)
  | _ -> false

(* Static shared assertions only. In particular, do not import 2020-12's
   contains/evaluated-item interaction into the earlier annotation semantics. *)
let rec shared_draft2019 path = function
  | `Bool _ as schema -> schema
  | `Assoc entries when has_legacy_tuple entries -> legacy_tuple shared_draft2019 path entries
  | `Assoc entries ->
      (* Only local annotation coverage is translated here. In particular,
         contains did not mark evaluated positions in the 2019 vocabulary. *)
      if List.exists (fun key -> get key entries <> None)
           ["unevaluatedProperties"; "unevaluatedItems"]
         && List.exists (fun key -> get key entries <> None)
              ["$ref"; "allOf"; "anyOf"; "oneOf"; "if"; "then"; "else";
               "dependentSchemas"; "contains"] then
        fail Unsupported_dialect path
          "Draft-2019-09 unevaluated rules require local annotation coverage";
      obj
        (List.filter_map
           (fun (key, value) ->
             let at = path ^ "/" ^ escape key in
             if List.mem key [ "$recursiveRef"; "$recursiveAnchor"; "$dynamicRef";
                              "$dynamicAnchor"; "prefixItems"; "dependencies" ] then
               fail Unsupported_dialect at "Keyword outside the static Draft-2019-09 adapter"
             else if key = "additionalItems" then None
             else
               let mapped =
                 if key = "$schema" then
                   match value with
                   | `String uri when draft2019_uri uri ->
                       `String "https://json-schema.org/draft/2020-12/schema"
                   | _ -> fail Unsupported_dialect at "Mixed Draft-2019-09 dialects unsupported"
                 else if List.mem key [ "properties"; "patternProperties"; "dependentSchemas" ] then
                   obj (List.map (fun (name, child) ->
                     (name, shared_draft2019 (at ^ "/" ^ escape name) child)) (fields at value))
                 else if List.mem key [ "allOf"; "anyOf"; "oneOf" ] then
                   match value with
                   | `List children -> `List (List.mapi (fun i child ->
                       shared_draft2019 (at ^ "/" ^ string_of_int i) child) children)
                   | _ -> fail Invalid_schema at "Expected schema array"
                 else if List.mem key [ "items"; "contains"; "additionalProperties";
                                         "propertyNames"; "if"; "then"; "else"; "not";
                                         "unevaluatedProperties"; "unevaluatedItems" ] then
                   match value with
                   | `List _ -> fail Unsupported_dialect at "Draft-2019-09 tuple adapter pending"
                   | _ -> shared_draft2019 at value
                 else value
               in Some (key, mapped))
           entries)
  | _ -> fail Invalid_schema path "Expected schema object or boolean"

let draft4_uri = function
  | "http://json-schema.org/draft-04/schema#"
  | "http://json-schema.org/draft-04/schema" ->
      true
  | _ -> false

let is_draft4 = function
  | `Assoc xs -> (
      match get "$schema" xs with
      | Some (`String uri) -> draft4_uri uri
      | _ -> false)
  | _ -> false

(* A checked adapter, not a change of dialect label. Run before resolution to
   check declarations, and on resolved schemas to check extension targets. *)
let rec adapt_draft4 ~integer_sensitive path = function
  | `Assoc xs when has_legacy_tuple xs ->
      legacy_tuple (adapt_draft4 ~integer_sensitive) path xs
  | `Assoc xs ->
      unique path xs;
      let integer_sensitive = integer_sensitive || List.mem_assoc "enum" xs in
      let incompatible =
        [
          "$id";
          "$anchor";
          "$defs";
          "const";
          "contains";
          "propertyNames";
          "if";
          "then";
          "else";
          "dependencies";
          "prefixItems";
          "dependentRequired";
          "dependentSchemas";
          "unevaluatedProperties";
          "unevaluatedItems";
          "minContains";
          "maxContains";
          "$vocabulary";
          "$dynamicRef";
          "$dynamicAnchor";
          "$recursiveRef";
          "$recursiveAnchor";
          "contentSchema";
        ]
      in
      let bound exclusive inclusive =
        match get exclusive xs with
        | None -> None
        | Some (`Bool flag) -> (
            match get inclusive xs with
            | Some value -> if flag then Some value else None
            | None ->
                fail Invalid_schema
                  (path ^ "/" ^ exclusive)
                  "Draft-04 exclusive bound requires its inclusive bound")
        | _ ->
            fail Invalid_schema
              (path ^ "/" ^ exclusive)
              "Draft-04 exclusive bound must be boolean"
      in
      let lower = bound "exclusiveMinimum" "minimum" in
      let upper = bound "exclusiveMaximum" "maximum" in
      obj
        (List.filter_map
           (fun (key, value) ->
             let at = path ^ "/" ^ escape key in
             if key = "id" then (
               match value with
               | `String identifier
                 when path = "#"
                      && ((String.length identifier > 8 && String.sub identifier 0 8 = "https://")
                          || (String.length identifier > 7 && String.sub identifier 0 7 = "http://"))
                      && not (String.contains identifier '#') ->
                   (* Local JSON Pointers still address this root resource.
                      Nonlocal references remain explicitly rejected by the
                      resolver; nested identifiers are not discarded. *)
                   None
               | `String _ ->
                   fail Unsupported_dialect at
                     "Draft-04 nested, relative or fragment identifiers require scoped resolution"
               | _ -> fail Invalid_schema at "Identifier must be a string")
             else if List.mem key incompatible then
               fail Unsupported_dialect at
                 "Keyword requires a separate Draft-04 compatibility rule"
             else if key = "additionalItems" then (
               (match value with
               | `Bool _ -> ()
               | `Assoc _ -> ignore (adapt_draft4 ~integer_sensitive at value)
               | _ -> fail Invalid_schema at "Expected boolean or schema");
               (* With a single items schema (or no items), this has no effect. *)
               match get "items" xs with
               | Some (`List _) ->
                   fail Unsupported_dialect at "Draft-04 tuple adapter pending"
               | _ -> None)
             else if
               key = "exclusiveMinimum" || (key = "minimum" && lower <> None)
             then
               if key = "exclusiveMinimum" then
                 Option.map (fun v -> (key, v)) lower
               else None
             else if
               key = "exclusiveMaximum" || (key = "maximum" && upper <> None)
             then
               if key = "exclusiveMaximum" then
                 Option.map (fun v -> (key, v)) upper
               else None
             else if key = "$schema" then
               match value with
               | `String uri when draft4_uri uri ->
                   Some
                     ( key,
                       `String "https://json-schema.org/draft/2020-12/schema" )
               | _ ->
                   fail Unsupported_dialect at
                     "Mixed dialects outside Draft-04 compatibility subset"
             else if
               key = "type"
               && (value = `String "integer"
                  ||
                  match value with
                  | `List ts -> List.mem (`String "integer") ts
                  | _ -> false)
             then
               if value <> `String "integer" then
                 fail Unsupported_dialect at
                   "Draft-04 integer lexical semantics in finite or composed \
                    domains pending"
               else Some (key, value)
             else if key = "required" && value = `List [] then
               fail Invalid_schema at "Draft-04 required must be nonempty"
             else if
               List.mem key [ "properties"; "patternProperties"; "definitions" ]
             then
               Some
                 ( key,
                   obj
                     (List.map
                        (fun (name, child) ->
                          ( name,
                            adapt_draft4
                              ~integer_sensitive:
                                (if key = "definitions" then false
                                 else integer_sensitive)
                              (at ^ "/" ^ escape name)
                              child ))
                        (fields at value)) )
             else if List.mem key [ "allOf"; "anyOf"; "oneOf" ] then
               match value with
               | `List children ->
                   Some
                     ( key,
                       `List
                         (List.mapi
                            (fun i child ->
                              adapt_draft4 ~integer_sensitive:true
                                (at ^ "/" ^ string_of_int i)
                                child)
                            children) )
               | _ -> fail Invalid_schema at "Expected array of schemas"
             else if key = "additionalProperties" then
               Some
                 ( key,
                   match value with
                   | `Bool _ -> value
                   | _ -> adapt_draft4 ~integer_sensitive at value )
             else if List.mem key [ "items"; "not" ] then
               match value with
               | `List _ when key = "items" ->
                   fail Unsupported_dialect at "Draft-04 tuple adapter pending"
               | _ ->
                   Some
                     ( key,
                       adapt_draft4
                         ~integer_sensitive:(integer_sensitive || key = "not")
                         at value )
             else Some (key, value))
           xs)
  | _ -> fail Invalid_schema path "Draft-04 schemas must be objects"

let shared_draft4 path schema =
  adapt_draft4 ~integer_sensitive:false path schema
