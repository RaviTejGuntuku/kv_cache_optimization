open Diagnostic
(** Decoded schema assertions. Instance-valued keywords remain opaque JSON. *)

type primitive = Null | Boolean | String | Number | Integer | Array | Object
type types = Single of primitive | Union of primitive list
type applicator = Any_of | One_of | All_of

type t = True | False | Reference of string | Assertions of assertions

and assertions = {
  keys : string list;
  source : Json.t;
  types : types option;
  numeric : Numeric_constraints.t;
  enum : Json.t list option;
  const : Json.t option;
  dialect : string option;
  min_length : int option;
  max_length : int option;
  pattern : string option;
  min_items : int option;
  max_items : int option;
  min_contains : int option;
  max_contains : int option;
  unique_items : bool;
  items : t option;
  prefix_items : t list;
  contains : t option;
  unevaluated_items : t option;
  properties : (string * t) list;
  pattern_properties : (string * t) list;
  required : string list;
  min_properties : int option;
  max_properties : int option;
  property_names : t option;
  additional_properties : t option;
  unevaluated_properties : t option;
  dependent_required : (string * string list) list option;
  applicators : (applicator * t list) list;
  negated : t option;
  condition : t option;
  consequent : t option;
  alternative : t option;
}

let primitive_name = function
  | Null -> "null"
  | Boolean -> "boolean"
  | String -> "string"
  | Number -> "number"
  | Integer -> "integer"
  | Array -> "array"
  | Object -> "object"

let applicator_name = function
  | Any_of -> "anyOf"
  | One_of -> "oneOf"
  | All_of -> "allOf"

let primitive path = function
  | "null" -> Null
  | "boolean" -> Boolean
  | "string" -> String
  | "number" -> Number
  | "integer" -> Integer
  | "array" -> Array
  | "object" -> Object
  | _ -> fail Invalid_schema path "Invalid type"

let empty =
  {
    keys = [];
    source = `Assoc [];
    types = None;
    numeric = Numeric_constraints.empty;
    enum = None;
    const = None;
    dialect = None;
    min_length = None;
    max_length = None;
    pattern = None;
    min_items = None;
    max_items = None;
    min_contains = None;
    max_contains = None;
    unique_items = false;
    items = None;
    prefix_items = [];
    contains = None;
    unevaluated_items = None;
    properties = [];
    pattern_properties = [];
    required = [];
    min_properties = None;
    max_properties = None;
    property_names = None;
    additional_properties = None;
    unevaluated_properties = None;
    dependent_required = None;
    applicators = [];
    negated = None;
    condition = None;
    consequent = None;
    alternative = None;
  }

let has key fields = List.mem key fields.keys

let without keys fields =
  {
    fields with
    keys = List.filter (fun k -> not (List.mem k keys)) fields.keys;
  }

let with_keys keys fields =
  {
    fields with
    keys = keys @ List.filter (fun k -> not (List.mem k keys)) fields.keys;
  }

let assertions path = function
  | Assertions fields -> fields
  | _ -> fail Invalid_schema path "Expected object schema"

let literal value =
  Assertions { empty with keys = [ "const" ]; const = Some value }

let rec decode ?reference ?(legacy_refs = false) path value =
  let decode = decode ?reference ~legacy_refs in
  (match value with `Assoc entries -> Schema_json.vocabulary path entries | _ -> ());
  match value with
  | `Assoc fields when Option.is_some reference && List.mem_assoc "$ref" fields
    ->
      let metadata =
        [ "$ref"; "$defs"; "definitions"; "$schema"; "$id"; "$anchor"; "$vocabulary" ]
        @ Schema_json.annotations
      in
      let target = (Option.get reference) path in
      if
        (not legacy_refs)
        && List.exists
             (fun (key, _) ->
               Schema_json.known_keyword key && not (List.mem key metadata))
             fields
      then
        Assertions
          {
            empty with
            keys = [ "allOf" ] @ List.filter (fun key -> List.mem_assoc key fields)
                [ "unevaluatedProperties"; "unevaluatedItems" ];
            source = value;
            unevaluated_properties = Option.map (decode (path ^ "/unevaluatedProperties"))
                (List.assoc_opt "unevaluatedProperties" fields);
            unevaluated_items = Option.map (decode (path ^ "/unevaluatedItems"))
                (List.assoc_opt "unevaluatedItems" fields);
            applicators =
              [
                ( All_of,
                  [
                    target;
                    decode path (`Assoc (List.filter (fun (key, _) ->
                        not (List.mem key [ "$ref"; "unevaluatedProperties"; "unevaluatedItems" ])) fields));
                  ] );
              ];
          }
      else target
  | `Bool true -> True
  | `Bool false -> False
  | `Assoc fields as source ->
      Schema_json.unique path fields;
      let at key = path ^ "/" ^ Schema_json.escape key in
      let get key = List.assoc_opt key fields in
      let string key =
        Option.map
          (function
            | `String s -> s
            | _ -> fail Invalid_schema (at key) "Expected string")
          (get key)
      in
      let bound key =
        Option.map
          (function
            | `Int n when n >= 0 -> n
            | _ -> fail Invalid_schema (at key) "Expected nonnegative integer")
          (get key)
      in
      let child key = Option.map (decode (at key)) (get key) in
      let types =
        match get "type" with
        | None -> None
        | Some (`String s) -> Some (Single (primitive path s))
        | Some (`List values) ->
            if
              values = []
              || List.length values
                 <> List.length (List.sort_uniq compare values)
            then
              fail Invalid_schema (at "type")
                "Expected nonempty unique type array";
            Some
              (Union
                 (List.map
                    (function
                      | `String s -> primitive (at "type") s
                      | _ ->
                          fail Invalid_schema (at "type") "Invalid union member")
                    values))
        | Some _ -> fail Invalid_schema path "Invalid type"
      in
      let enum =
        match get "enum" with
        | None -> None
        | Some (`List values) -> Some values
        | Some _ -> fail Invalid_schema path "enum must be an array"
      in
      let schema_map keyword =
        match get keyword with
        | None -> []
        | Some value ->
            let fields = Schema_json.fields (at keyword) value in
            Schema_json.unique (at keyword) fields;
            List.map
              (fun (name, value) ->
                (name, decode (at keyword ^ "/" ^ Schema_json.escape name) value))
              fields
      in
      let properties = schema_map "properties" in
      let pattern_properties = schema_map "patternProperties" in
      let required =
        match get "required" with
        | None -> []
        | Some value -> Schema_json.names (at "required") value
      in
      let dependent_required =
        Option.map
          (fun value ->
            let fields = Schema_json.fields (at "dependentRequired") value in
            Schema_json.unique (at "dependentRequired") fields;
            List.map
              (fun (name, value) ->
                ( name,
                  Schema_json.names
                    (at "dependentRequired" ^ "/" ^ Schema_json.escape name)
                    value ))
              fields)
          (get "dependentRequired")
      in
      let applicators =
        List.filter_map
          (fun kind ->
            let key = applicator_name kind in
            match get key with
            | None -> None
            | Some (`List children) ->
                Some
                  ( kind,
                    List.mapi
                      (fun i child ->
                        decode (at key ^ "/" ^ string_of_int i) child)
                      children )
            | Some _ -> fail Invalid_schema (at key) "Expected array of schemas")
          [ Any_of; One_of; All_of ]
      in
      let unique_items =
        match get "uniqueItems" with
        | None -> false
        | Some (`Bool b) -> b
        | _ ->
            fail Invalid_schema (at "uniqueItems") "uniqueItems must be boolean"
      in
      Assertions
        {
          keys =
            List.filter
              (fun key ->
                Schema_json.known_keyword key
                && key <> "$vocabulary"
                && not
                     (Option.is_some reference
                     && List.mem key
                          [ "$defs"; "definitions"; "$id"; "$anchor" ]))
              (List.map fst fields);
          source;
          types;
          numeric = Numeric_constraints.decode path fields;
          enum;
          const = get "const";
          dialect = Option.map (function
              | "http://json-schema.org/draft/2020-12/schema"
              | "http://json-schema.org/draft/2020-12/schema#" ->
                  "https://json-schema.org/draft/2020-12/schema"
              | uri -> uri) (string "$schema");
          min_length = bound "minLength";
          max_length = bound "maxLength";
          pattern = string "pattern";
          min_items = bound "minItems";
          max_items = bound "maxItems";
          min_contains = bound "minContains";
          max_contains = bound "maxContains";
          unique_items;
          properties;
          pattern_properties;
          required;
          min_properties = bound "minProperties";
          max_properties = bound "maxProperties";
          property_names = child "propertyNames";
          dependent_required;
          applicators;
          items = child "items";
          prefix_items =
            (match get "prefixItems" with
            | None -> []
            | Some (`List children) ->
                List.mapi
                  (fun i child ->
                    decode (at "prefixItems" ^ "/" ^ string_of_int i) child)
                  children
            | _ ->
                fail Invalid_schema (at "prefixItems")
                  "Expected array of schemas");
          contains = child "contains";
          unevaluated_items = child "unevaluatedItems";
          additional_properties = child "additionalProperties";
          unevaluated_properties = child "unevaluatedProperties";
          negated = child "not";
          condition = child "if";
          consequent = child "then";
          alternative = child "else";
        }
  | _ -> fail Invalid_schema path "Expected object or boolean schema"

(** Only for model-facing branch descriptions, never for compilation. *)
let source = function
  | Reference target -> `Assoc [ ("$ref", `String target) ]
  | True -> `Bool true
  | False -> `Bool false
  | Assertions fields -> fields.source
