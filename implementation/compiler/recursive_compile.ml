open Diagnostic

let compile ?numeric_profile ?default_max_value_bytes ?default_max_items ?default_max_properties ?default_max_key_bytes ~max_output_bytes ~max_recursive_calls ~draft2019 ~draft6 ~draft7
    ~draft4 graph =
  let numeric_domains = Lower.create_numeric_domain_cache () in
  let string_domains = Lower.create_string_domain_cache () in
  let nodes = Hashtbl.create 32 and decoded = Hashtbl.create 32 in
  List.iter
    (fun (node : Reference_graph.node) -> Hashtbl.add nodes node.location node)
    (Reference_graph.nodes graph);
  let recursive = Hashtbl.create 32 in
  List.iter
    (fun (component : Reference_graph.component) ->
      if component.recursive then
        List.iter
          (fun path -> Hashtbl.replace recursive path ())
          component.locations)
    (Reference_graph.components graph);
  (* Adapters rename tuple keyword locations. Reference targets remain source
     locations in the graph; only lookup paths produced by decoding are mapped.
     Deepest-first rewrites preserve nested tuple paths and property names. *)
  let source_reference_locations root =
    let beneath prefix path =
      path = prefix || String.starts_with ~prefix:(prefix ^ "/") path
    in
    let tuple_roots = Reference_graph.nodes graph
      |> List.filter_map (fun (node : Reference_graph.node) ->
          if beneath root node.location then
            match node.source with
            | `Assoc fields -> (match List.assoc_opt "items" fields with
                | Some (`List _) -> Some node.location | _ -> None)
            | _ -> None
          else None)
      |> List.sort (fun a b -> compare (String.length b) (String.length a))
    in
    let rename path tuple =
      let replace old_key new_key =
        let prefix = tuple ^ "/" ^ old_key in
        if beneath prefix path then
          Some (tuple ^ "/" ^ new_key
                ^ String.sub path (String.length prefix) (String.length path - String.length prefix))
        else None
      in
      match replace "items" "prefixItems" with
      | Some path -> path
      | None -> Option.value (replace "additionalItems" "items") ~default:path
    in
    let locations = Hashtbl.create 16 in
    List.iter (fun (node : Reference_graph.node) ->
        if Option.is_some node.reference && beneath root node.location then
          Hashtbl.add locations (List.fold_left rename node.location tuple_roots) node.location)
      (Reference_graph.nodes graph);
    locations
  in
  let rec decode path =
    match Hashtbl.find_opt decoded path with
    | Some schema -> schema
    | None ->
        let node = Hashtbl.find nodes path in
        let source =
          if draft2019 then Dialect.shared_draft2019 path node.source
          else if draft4 then Dialect.shared_draft4 path node.source
          else if draft6 then Dialect.shared_draft6 path node.source
          else if draft7 then Dialect.shared_draft7 path node.source
          else node.source
        in
        let locations = if draft4 || draft7 || draft2019 then source_reference_locations path
          else Hashtbl.create 0 in
        let reference at =
          let source_at = Option.value (Hashtbl.find_opt locations at) ~default:at in
          match (Hashtbl.find nodes source_at).reference with
          | Some target ->
              if Hashtbl.mem recursive target then Schema.Reference target
              else decode target
          | None ->
              fail Construction_unavailable at
                "Missing canonical reference target"
        in
        let schema =
          Normalize.schema
            (Schema.decode ~reference ~legacy_refs:(draft4 || draft7) path
               source)
        in
        Hashtbl.add decoded path schema;
        schema
  in
  let memo = Hashtbl.create 64 in
  let rec construct remaining path =
    let key = (path, remaining) in
    match Hashtbl.find_opt memo key with
    | Some (Ok body) -> body
    | Some (Error (code, at, message)) -> fail code at message
    | None -> (
        let result =
          try
            let reference at target =
              let next =
                remaining - if Hashtbl.mem recursive target then 1 else 0
              in
              if next < 0 then
                fail
                  (if !Diagnostic.schema_preserving then Empty_within_generation_domain
                   else No_instance_within_limits)
                  at "Recursive-call allowance exhausted";
              Plan.make (Plan.Call (construct next target))
            in
            let body =
              Lower.compile ?numeric_profile ?default_max_value_bytes ?default_max_items ?default_max_properties ?default_max_key_bytes ~numeric_domains ~string_domains ~reference
                ~integer_wire:
                  (if draft4 then Numeric_language.Digits_only
                   else Numeric_language.Mathematical)
                ~max_output_bytes path (decode path)
            in
            if Plan.minimum_bytes body > max_output_bytes then
              fail No_instance_within_limits path
                "Recursive state exceeds output byte budget";
            Ok body
          with Failure_code (code, at, message) -> Error (code, at, message)
        in
        Hashtbl.add memo key result;
        match result with
        | Ok body -> body
        | Error (code, at, message) -> fail code at message)
  in
  construct max_recursive_calls "#"
