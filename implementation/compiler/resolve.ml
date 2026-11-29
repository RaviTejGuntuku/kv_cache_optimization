open Json.Util
open Diagnostic
open Schema_json

type applicator_context = Independent | Conjunction of int ref | Choice

type resolver = {
  target : string -> string -> string * Json.t;
  changes_resource : string -> (string * Json.t) list -> bool;
}

(* Static resolver for document-local pointers and named anchors. It never
   fetches dependencies or unrolls recursion. Modern reference siblings are
   intersected; legacy siblings retain their dialect semantics. *)
let make_resolver ~tuple_items ~draft7 ~draft4 root =
  if not draft4 then
    let resources = Static_resources.create ~legacy_ids:draft7 ~tuple_items:(tuple_items || draft7) root in
    { target = Static_resources.target resources; changes_resource = (fun _ _ -> false) }
  else
  let decode_fragment at reference =
    let hex = function
      | '0' .. '9' as c -> Char.code c - Char.code '0'
      | 'a' .. 'f' as c -> Char.code c - Char.code 'a' + 10
      | 'A' .. 'F' as c -> Char.code c - Char.code 'A' + 10
      | _ -> fail Invalid_schema at "Invalid percent escape in reference"
    in
    let decoded = Buffer.create (String.length reference) in
    let rec loop i =
      if i < String.length reference then
        if reference.[i] = '%' then (
          if i + 2 >= String.length reference then
            fail Invalid_schema at "Truncated percent escape in reference";
          Buffer.add_char decoded
            (Char.chr ((16 * hex reference.[i + 1]) + hex reference.[i + 2]));
          loop (i + 3))
        else (
          Buffer.add_char decoded reference.[i];
          loop (i + 1))
    in
    loop 0;
    let result = Buffer.contents decoded in
    ignore (chars at result);
    result
  in
  let anchors = Hashtbl.create 16 in
  let resource_boundaries = Hashtbl.create 16 in
  let valid_anchor name =
    let first = function 'a' .. 'z' | 'A' .. 'Z' | '_' -> true | _ -> false in
    let rest = function '0' .. '9' | '-' | '.' -> true | c -> first c in
    String.length name > 0 && first name.[0] && String.for_all rest name
  in
  let legacy_anchor path xs =
    if not draft7 then None
    else
      let identifier =
        match get "$id" xs with
        | None -> None
        | Some (`String value) -> Some value
        | _ -> fail Invalid_schema (path ^ "/$id") "Identifier must be a string"
      in
      if List.mem_assoc "$ref" xs then None
      else
        match identifier with
        | Some "#" -> None
        | Some id when String.length id > 0 && id.[0] = '#' ->
            let name = String.sub id 1 (String.length id - 1) in
            let letter = function
              | 'a' .. 'z' | 'A' .. 'Z' -> true
              | _ -> false
            in
            let rest = function
              | '0' .. '9' | '-' | '_' | ':' | '.' -> true
              | c -> letter c
            in
            if name <> "" && letter name.[0] && String.for_all rest name then
              Some name
            else
              fail Unsupported_dialect (path ^ "/$id")
                "Draft-07 nonempty identifier fragments outside plain-name \
                 syntax have undefined semantics"
        | Some id
          when String.contains id '#' && id.[String.length id - 1] <> '#' ->
            fail Unsupported_dialect (path ^ "/$id")
              "Draft-07 identifiers combining a resource URI and nonempty \
               fragment require an explicit compatibility rule"
        | None | Some _ -> None
  in
  let changes_resource path xs =
    List.mem_assoc "$id" xs
    && legacy_anchor path xs = None
    && not (draft7 && List.mem_assoc "$ref" xs)
  in
  (* Index only schema-valued locations. Annotation/instance payloads cannot
     declare anchors, and a nested resource has its own anchor namespace. *)
  let rec index path schema =
    match schema with
    | `Assoc xs when path <> "#" && changes_resource path xs ->
        Hashtbl.replace resource_boundaries path ()
    | `Assoc xs when path = "#" || not (changes_resource path xs) ->
        let legacy = legacy_anchor path xs in
        (match
           if draft7 then Option.map (fun name -> `String name) legacy
           else if draft4 then None
           else get "$anchor" xs
         with
        | None -> ()
        | Some (`String name) when legacy <> None || valid_anchor name ->
            if Hashtbl.mem anchors name then
              fail Invalid_schema
                (path ^ if draft7 then "/$id" else "/$anchor")
                "Duplicate resource anchor";
            Hashtbl.add anchors name (path, schema)
        | _ -> fail Invalid_schema (path ^ "/$anchor") "Invalid anchor name");
        List.iter
          (fun (key, value) ->
            let at = path ^ "/" ^ escape key in
            if
              ((draft7 || draft4) && key = "definitions")
              || (not (draft7 || draft4))
                 && List.mem key [ "$defs"; "dependentSchemas" ]
              || List.mem key [ "properties"; "patternProperties" ]
            then
              List.iter
                (fun (name, child) -> index (at ^ "/" ^ escape name) child)
                (fields at value)
            else if (draft7 || draft4 || tuple_items) && key = "items"
                    && (match value with `List _ -> true | _ -> false) then
              List.iteri (fun i child -> index (at ^ "/" ^ string_of_int i) child)
                (to_list value)
            else if (draft7 || draft4 || tuple_items) && key = "additionalItems"
                    && (match get "items" xs with Some (`List _) -> true | _ -> false) then
              index at value
            else if List.mem key [ "allOf"; "anyOf"; "oneOf"; "prefixItems" ]
            then
              List.iteri
                (fun i child -> index (at ^ "/" ^ string_of_int i) child)
                (to_list value)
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
            then index at value)
          xs
    | _ -> ()
  in
  index "#" root;
  let decode at token =
    let b = Buffer.create (String.length token) in
    let rec loop i =
      if i < String.length token then
        if token.[i] = '~' then (
          if
            i + 1 >= String.length token
            || not (List.mem token.[i + 1] [ '0'; '1' ])
          then fail Invalid_schema at "Invalid JSON Pointer escape";
          Buffer.add_char b (if token.[i + 1] = '0' then '~' else '/');
          loop (i + 2))
        else (
          Buffer.add_char b token.[i];
          loop (i + 1))
    in
    loop 0;
    Buffer.contents b
  in
  let resolve at reference =
    if reference = "" || reference = "#" then ("#", root)
    else if
      String.length reference > 1 && reference.[0] = '#' && reference.[1] <> '/'
    then
      if draft4 then
        fail Construction_unavailable at
          "Legacy fragment identifiers require the legacy resolver"
      else
        let name = String.sub reference 1 (String.length reference - 1) in
        match Hashtbl.find_opt anchors name with
        | Some schema -> schema
        | None -> fail Missing_dependency at "Local anchor target not found"
    else if String.length reference < 2 || String.sub reference 0 2 <> "#/" then
      fail Missing_dependency at
        "Nonlocal reference is not in the supported legacy dependency registry"
    else
      let pointer_path = ref "#" in
      let target =
        List.fold_left
          (fun node token ->
            let key = decode at token in
            pointer_path := !pointer_path ^ "/" ^ escape key;
            if Hashtbl.mem resource_boundaries !pointer_path then
              fail Construction_unavailable at
                "Pointer crosses a nested schema resource; scoped resolution \
                 pending";
            match node with
            | `Assoc xs -> (
                match get key xs with
                | Some v -> v
                | None ->
                    fail Missing_dependency at
                      "Local reference target not found")
            | `List xs -> (
                try
                  let i = int_of_string key in
                  if i < 0 || string_of_int i <> key then raise Not_found;
                  List.nth xs i
                with _ ->
                  fail Missing_dependency at
                    "Local reference array target not found")
            | _ -> fail Missing_dependency at "Local reference target not found")
          root
          (String.split_on_char '/'
             (String.sub reference 2 (String.length reference - 2)))
      in
      (!pointer_path, target)
  in
  {
    target =
      (fun path reference ->
        resolve path (decode_fragment (path ^ "/$ref") reference));
    changes_resource;
  }

let reference_graph ?(draft7 = false) ?(draft4 = false) ?(tuple_items = false) root =
  let resolver = make_resolver ~tuple_items ~draft7 ~draft4 root in
  let check path = function
    | `Assoc fields when path <> "#" && resolver.changes_resource path fields ->
        fail Construction_unavailable path
          "Nested schema resources require the full resolver"
    | _ -> ()
  in
  Reference_graph.build ~tuple_items ~legacy:(draft4 || draft7) ~check
    ~resolve:resolver.target root

let local_refs ?(draft7 = false) ?(draft4 = false) ?(tuple_items = false) root =
  let resolver = make_resolver ~tuple_items ~draft7 ~draft4 root in
  let changes_resource = resolver.changes_resource in
  (* A type assertion in every alternative separates this decision from
     choices made after selecting that alternative. Number and integer overlap. *)
  let separated_types xs keyword =
    match get keyword xs with
    | Some (`List branches) ->
        let types =
          List.map
            (function
              | `Assoc fields when not (List.mem_assoc "$ref" fields) -> (
                  match get "type" fields with
                  | Some (`String name)
                    when List.mem name
                           [
                             "null";
                             "boolean";
                             "number";
                             "integer";
                             "string";
                             "array";
                             "object";
                           ] ->
                      Some (if name = "integer" then "number" else name)
                  | _ -> None)
              | _ -> None)
            branches
        in
        branches <> []
        && List.for_all Option.is_some types
        && List.length (List.sort_uniq compare types) = List.length types
    | _ -> false
  in
  let rec walk path stack inside_app schema =
    match schema with
    | `Assoc xs -> (
        if path <> "#" && changes_resource path xs then
          fail Construction_unavailable path
            "Nested schema resources require the full resolver";
        match get "$ref" xs with
        | Some (`String reference) ->
            (match get "$schema" xs with
            | None
            | Some (`String "http://json-schema.org/draft/2020-12/schema")
            | Some (`String "http://json-schema.org/draft/2020-12/schema#")
            | Some (`String "https://json-schema.org/draft/2020-12/schema")
            | Some (`String "https://json-schema.org/draft/2020-12/schema#") ->
                ()
            | Some (`String uri)
              when Dialect.draft2019_uri uri
                   || (draft7 && (Dialect.draft7_uri uri || Dialect.draft6_uri uri))
                   || (draft4 && Dialect.draft4_uri uri) ->
                ()
            | Some (`String _) ->
                fail Unsupported_dialect path
                  "First slice supports Draft 2020-12 only"
            | _ -> fail Invalid_schema path "Dialect must be a string");
            let has_assertion_siblings =
              List.exists
                (fun (k, _) ->
                  known_keyword k
                  && not
                       (List.mem k
                          ([
                             "$ref";
                             "$defs";
                             "definitions";
                             "$schema";
                             "$id";
                             "$anchor";
                           ]
                          @ annotations)))
                xs
            in
            let target, target_schema = resolver.target path reference in
            if List.mem target stack then
              fail Construction_unavailable path "Recursive productivity constructor pending";
            if has_assertion_siblings && not (draft4 || draft7) then (
              let context = match inside_app with
                | Independent -> Conjunction (ref 0)
                | Conjunction _ -> inside_app
                | Choice -> fail Unsupported_combination path
                    "Same-instance applicator composition is outside the initial policy"
              in
              let closures, siblings = List.partition
                  (fun (key, _) -> List.mem key [ "unevaluatedProperties"; "unevaluatedItems" ])
                  (List.remove_assoc "$ref" xs) in
              let expanded = walk target (target :: stack) context target_schema in
              let siblings = List.filter (fun (key, _) ->
                  not (List.mem key [ "$defs"; "definitions"; "$id"; "$anchor" ])) siblings in
              let siblings = walk path stack context (obj siblings) in
              let closures = List.map (fun (key, schema) ->
                  key, walk (path ^ "/" ^ escape key) stack Independent schema) closures in
              obj (closures @ [ ("allOf", `List [ expanded; siblings ]) ]))
            else walk target (target :: stack) inside_app target_schema
        | Some _ -> fail Invalid_schema path "Reference must be a string"
        | None ->
            let applicators =
              List.filter
                (fun k -> List.mem_assoc k xs)
                [ "anyOf"; "oneOf"; "allOf" ]
            in
            let app = applicators <> [] in
            let pure_conjunction = applicators = [ "allOf" ] in
            (if app && inside_app <> Independent then
               let single_choice =
                 applicators = [ "anyOf" ] || applicators = [ "oneOf" ]
               in
               match inside_app with
               | Conjunction _ when pure_conjunction -> ()
               | Conjunction count when single_choice && !count = 0 ->
                   incr count
               | _ ->
                   fail Unsupported_combination path
                     "Same-instance applicator composition is outside the \
                      initial policy");
            let type_partition =
              match applicators with
              | [ (("oneOf" | "anyOf") as keyword) ] ->
                  separated_types xs keyword
              | _ -> false
            in
            let child_context =
              if type_partition then Independent
              else if pure_conjunction then
                match inside_app with
                | Conjunction _ -> inside_app
                | _ -> Conjunction (ref 0)
              else Choice
            in
            obj
              (List.filter_map
                 (fun (k, v) ->
                   let at = path ^ "/" ^ escape k in
                   if List.mem k [ "$defs"; "definitions"; "$id"; "$anchor" ]
                   then None
                   else if
                     List.mem k
                       [ "properties"; "patternProperties"; "dependentSchemas" ]
                   then
                     Some
                       ( k,
                         obj
                           (List.map
                              (fun (name, child) ->
                                ( name,
                                  walk
                                    (at ^ "/" ^ escape name)
                                    stack
                                    (if
                                       k = "dependentSchemas"
                                       && (inside_app <> Independent || app)
                                     then Choice
                                     else Independent)
                                    child ))
                              (fields at v)) )
                   else if
                     List.mem k [ "allOf"; "anyOf"; "oneOf"; "prefixItems" ]
                   then
                     Some
                       ( k,
                         `List
                           (List.mapi
                              (fun i child ->
                                walk
                                  (at ^ "/" ^ string_of_int i)
                                  stack
                                  (if k = "prefixItems" then Independent
                                   else child_context)
                                  child)
                              (to_list v)) )
                   else if (draft7 || draft4 || tuple_items) && k = "items"
                           && (match v with `List _ -> true | _ -> false) then
                     Some (k, `List (List.mapi (fun i child ->
                       walk (at ^ "/" ^ string_of_int i) stack Independent child) (to_list v)))
                   else if (draft7 || draft4 || tuple_items) && k = "additionalItems"
                           && (match get "items" xs with Some (`List _) -> true | _ -> false) then
                     Some (k, walk at stack Independent v)
                   else if
                     List.mem k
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
                     Some
                       ( k,
                         walk at stack
                           (if
                              List.mem k [ "if"; "then"; "else"; "not" ]
                              && (inside_app <> Independent || app)
                            then Choice
                            else Independent)
                           v )
                   else Some (k, v))
                 xs))
    | _ -> schema
  in
  walk "#" [] Independent root
