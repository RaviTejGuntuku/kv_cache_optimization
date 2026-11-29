open Diagnostic

type context = Independent | Choice | Conjunction of int ref

let type_partition keyword fields =
  match List.assoc_opt keyword fields with
  | Some (`List branches) when branches <> [] ->
      let types =
        List.map
          (function
            | `Assoc fields when not (List.mem_assoc "$ref" fields) -> (
                match List.assoc_opt "type" fields with
                | Some (`String name)
                  when List.mem name
                         [
                           "null";
                           "boolean";
                           "string";
                           "number";
                           "integer";
                           "array";
                           "object";
                         ] ->
                    Some (if name = "integer" then "number" else name)
                | _ -> None)
            | _ -> None)
          branches
      in
      List.for_all Option.is_some types
      && List.length (List.sort_uniq compare types) = List.length types
  | _ -> false

let check ?(tuple_items = false) ~legacy graph =
  let nodes = Hashtbl.create 32
  and memo = Hashtbl.create 32
  and active = Hashtbl.create 32 in
  List.iter
    (fun (node : Reference_graph.node) -> Hashtbl.add nodes node.location node)
    (Reference_graph.nodes graph);
  let reject path =
    fail Unsupported_combination path
      "Same-instance applicator composition is outside the initial policy"
  in
  let conjunction = function
    | Independent -> Conjunction (ref 0)
    | Conjunction _ as context -> context
    | Choice -> reject "#"
  in
  let rec visit path context =
    let key =
      ( path,
        match context with
        | Independent -> 0
        | Choice -> 1
        | Conjunction n -> 2 + !n )
    in
    match Hashtbl.find_opt memo key with
    | Some count -> (
        match context with Conjunction n -> n := count | _ -> ())
    | None when Hashtbl.mem active key -> ()
    | None ->
        Hashtbl.add active key ();
        let node = Hashtbl.find nodes path in
        (match node.source with
        | `Assoc fields -> (
            match node.reference with
            | None -> check_fields path context fields
            | Some target ->
                let metadata =
                  [
                    "$ref"; "$defs"; "definitions"; "$schema"; "$id"; "$anchor";
                  ]
                  @ Schema_json.annotations
                in
                let siblings =
                  (not legacy)
                  && List.exists
                       (fun (key, _) ->
                         Schema_json.known_keyword key
                         && not (List.mem key metadata))
                       fields
                in
                if siblings then (
                  let context = conjunction context in
                  visit target context;
                  check_fields path context (List.remove_assoc "$ref" fields))
                else visit target context)
        | _ -> ());
        Hashtbl.remove active key;
        Hashtbl.add memo key (match context with Conjunction n -> !n | _ -> 0)
  and check_fields path context fields =
    let applicators =
      List.filter
        (fun key -> List.mem_assoc key fields)
        [ "anyOf"; "oneOf"; "allOf" ]
    in
    let app = applicators <> [] in
    let pure_conjunction = applicators = [ "allOf" ] in
    (if app && context <> Independent then
       match context with
       | Conjunction _ when pure_conjunction -> ()
       | Conjunction n
         when (applicators = [ "anyOf" ] || applicators = [ "oneOf" ]) && !n = 0
         ->
           incr n
       | _ -> reject path);
    let separated =
      match applicators with
      | [ (("anyOf" | "oneOf") as keyword) ] -> type_partition keyword fields
      | _ -> false
    in
    let children =
      if separated then Independent
      else if pure_conjunction then conjunction context
      else Choice
    in
    List.iter
      (fun (key, value) ->
        let at = path ^ "/" ^ Schema_json.escape key in
        if
          List.mem key [ "properties"; "patternProperties"; "dependentSchemas" ]
        then
          List.iter
            (fun (name, _) ->
              visit
                (at ^ "/" ^ Schema_json.escape name)
                (if key = "dependentSchemas" && (context <> Independent || app)
                 then Choice
                 else Independent))
            (Schema_json.fields at value)
        else if List.mem key [ "allOf"; "anyOf"; "oneOf"; "prefixItems" ] then
          List.iteri
            (fun index _ ->
              visit
                (at ^ "/" ^ string_of_int index)
                (if key = "prefixItems" then Independent else children))
            (Json.Util.to_list value)
        else if
          (legacy || tuple_items) && key = "items"
          && match value with `List _ -> true | _ -> false
        then
          List.iteri
            (fun index _ -> visit (at ^ "/" ^ string_of_int index) Independent)
            (Json.Util.to_list value)
        else if (legacy || tuple_items) && key = "additionalItems"
                && (match List.assoc_opt "items" fields with Some (`List _) -> true | _ -> false)
        then visit at Independent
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
          visit at
            (if
               List.mem key [ "if"; "then"; "else"; "not" ]
               && (context <> Independent || app)
             then Choice
             else Independent))
      fields
  in
  visit "#" Independent
