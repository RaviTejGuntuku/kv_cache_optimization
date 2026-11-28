open Diagnostic
open Schema_json

type resource = { uri : Uri.t; location : string; schema : Json.t }
type t = {
  resources : (string, resource) Hashtbl.t;
  anchors : ((string * string), string * Json.t) Hashtbl.t;
  scopes : (string, resource) Hashtbl.t;
  indexed : (string, unit) Hashtbl.t;
  tuple_items : bool;
  legacy_ids : bool;
}

let uri_key uri = Uri.to_string (Uri.with_fragment uri None)

let parse_uri path text =
  let hex = function '0'..'9' | 'a'..'f' | 'A'..'F' -> true | _ -> false in
  let rec check i =
    if i < String.length text then (
      if Char.code text.[i] <= 32 || Char.code text.[i] = 127 then
        fail Invalid_schema path "Whitespace/control character in URI";
      if text.[i] = '%' then (
        if i + 2 >= String.length text || not (hex text.[i+1] && hex text.[i+2]) then
          fail Invalid_schema path "Invalid URI percent escape";
        check (i+3))
      else check (i+1))
  in
  check 0;
  Uri.of_string text

let valid_anchor name =
  let first = function 'a'..'z' | 'A'..'Z' | '_' -> true | _ -> false in
  let rest = function '0'..'9' | '-' | '.' -> true | c -> first c in
  name <> "" && first name.[0] && String.for_all rest name

let valid_legacy_anchor name =
  let first = function 'a'..'z' | 'A'..'Z' -> true | _ -> false in
  let rest = function '0'..'9' | '-' | '_' | ':' | '.' -> true | c -> first c in
  name <> "" && first name.[0] && String.for_all rest name

let add_resource registry resource =
  let key = uri_key resource.uri in
  match Hashtbl.find_opt registry.resources key with
  | Some existing when existing.location <> resource.location ->
      fail Invalid_schema resource.location "Duplicate bundled resource identifier"
  | _ -> Hashtbl.replace registry.resources key resource

let rec index registry inherited location schema =
  if not (Hashtbl.mem registry.indexed location) then (
    Hashtbl.add registry.indexed location ();
    (match schema with
     | `Assoc fields -> (match get "$id" fields with
         | None | Some (`String _) -> ()
         | _ -> fail Invalid_schema (location ^ "/$id") "Identifier must be a string")
     | _ -> ());
    let identifier_fields = match schema with
      | `Assoc fields when not (registry.legacy_ids && List.mem_assoc "$ref" fields) -> fields
      | _ -> [] in
    let legacy_anchor = ref None in
    let resource = match schema with
      | `Assoc _ -> (match get "$id" identifier_fields with
          | None -> inherited
          | Some (`String identifier) ->
              let uri = Uri.resolve "" inherited.uri (parse_uri (location ^ "/$id") identifier) in
              (match Uri.fragment uri with
               | Some name when name <> "" && registry.legacy_ids ->
                   if identifier.[0] <> '#' || not (valid_legacy_anchor name) then
                     fail Unsupported_dialect (location ^ "/$id")
                       "Legacy identifier fragments require a plain-name local identifier";
                   legacy_anchor := Some name;
                   inherited
               | Some name when name <> "" ->
                   fail Invalid_schema (location ^ "/$id") "Modern resource identifier has a nonempty fragment"
               | _ when registry.legacy_ids && identifier = "#" -> inherited
               | _ ->
                   let resource = { uri = Uri.with_fragment uri None; location; schema } in
                   add_resource registry resource;
                   resource)
          | _ -> fail Invalid_schema (location ^ "/$id") "Identifier must be a string")
      | _ -> inherited
    in
    Hashtbl.replace registry.scopes location resource;
    match schema with
    | `Assoc fields ->
        (match (if registry.legacy_ids then Option.map (fun name -> `String name) !legacy_anchor
                else get "$anchor" fields) with
         | None -> ()
         | Some (`String name) when (if registry.legacy_ids then valid_legacy_anchor name else valid_anchor name) ->
             let key = uri_key resource.uri, name in
             if Hashtbl.mem registry.anchors key then
               fail Invalid_schema (location ^ "/$anchor") "Duplicate anchor in resource";
             Hashtbl.add registry.anchors key (location, schema)
         | _ -> fail Invalid_schema (location ^ "/$anchor") "Invalid anchor name");
        List.iter (fun (key, value) ->
            let at = location ^ "/" ^ escape key in
            if List.mem key [ "definitions"; "properties"; "patternProperties" ]
               || (not registry.legacy_ids && List.mem key [ "$defs"; "dependentSchemas" ]) then
              List.iter (fun (name, child) -> index registry resource (at ^ "/" ^ escape name) child)
                (Schema_json.fields at value)
            else if List.mem key [ "allOf"; "anyOf"; "oneOf"; "prefixItems" ]
                    || (registry.tuple_items && key = "items" && match value with `List _ -> true | _ -> false) then
              List.iteri (fun i child -> index registry resource (at ^ "/" ^ string_of_int i) child)
                (Json.Util.to_list value)
            else if List.mem key [ "items"; "additionalProperties"; "unevaluatedProperties";
                                   "unevaluatedItems"; "contains"; "propertyNames";
                                   "if"; "then"; "else"; "not" ]
                    || (registry.tuple_items && key = "additionalItems"
                        && match get "items" fields with Some (`List _) -> true | _ -> false) then
              index registry resource at value) fields
    | _ -> ())

let create ?(legacy_ids = false) ~tuple_items schema =
  let registry = { resources = Hashtbl.create 16; anchors = Hashtbl.create 16;
                   scopes = Hashtbl.create 32; indexed = Hashtbl.create 32; tuple_items; legacy_ids } in
  let root = { uri = Uri.empty; location = "#"; schema } in
  add_resource registry root;
  index registry root "#" schema;
  registry

let rec scope registry location =
  match Hashtbl.find_opt registry.scopes location with
  | Some resource -> resource
  | None -> (match String.rindex_opt location '/' with
      | Some slash -> scope registry (String.sub location 0 slash)
      | None -> Hashtbl.find registry.scopes "#")

let pointer_token path token =
  let result = Buffer.create (String.length token) in
  let rec decode i =
    if i < String.length token then
      if token.[i] = '~' then (
        if i+1 >= String.length token || not (List.mem token.[i+1] [ '0'; '1' ]) then
          fail Invalid_schema path "Invalid JSON Pointer escape";
        Buffer.add_char result (if token.[i+1] = '0' then '~' else '/');
        decode (i+2))
      else (Buffer.add_char result token.[i]; decode (i+1))
  in decode 0; Buffer.contents result

let target registry at reference =
  let base = scope registry at in
  let uri = Uri.resolve "" base.uri (parse_uri (at ^ "/$ref") reference) in
  let resource = match Hashtbl.find_opt registry.resources (uri_key uri) with
    | Some resource -> resource
    | None -> fail Missing_dependency at "Static reference resource is not bundled"
  in
  let fragment = Option.value (Uri.fragment uri) ~default:"" in
  ignore (chars at fragment);
  if fragment = "" then resource.location, resource.schema
  else if fragment.[0] <> '/' then
    match Hashtbl.find_opt registry.anchors (uri_key resource.uri, fragment) with
    | Some target -> target
    | None -> fail Missing_dependency at "Anchor target not found in resource"
  else
    let location, schema = List.fold_left (fun (location, schema) token ->
        let key = pointer_token at token in
        let child = match schema with
          | `Assoc entries -> (match get key entries with Some child -> child
              | None -> fail Missing_dependency at "Static pointer target not found")
          | `List entries -> (try
              let index = int_of_string key in
              if index < 0 || string_of_int index <> key then raise Not_found;
              List.nth entries index
            with _ -> fail Missing_dependency at "Static array pointer target not found")
          | _ -> fail Missing_dependency at "Static pointer target not found"
        in location ^ "/" ^ escape key, child)
        (resource.location, resource.schema)
        (String.split_on_char '/' (String.sub fragment 1 (String.length fragment - 1))) in
    (* Explicit pointers can promote an extension-contained object to a schema.
       Its resource context is inherited from the nearest indexed ancestor. *)
    index registry (scope registry location) location schema;
    location, schema
