open Diagnostic

let presence_only = function
  | `List branches when branches <> [] ->
      List.for_all
        (function
          | `Assoc fields ->
              List.for_all
                (fun (key, _) ->
                  (not (Schema_json.known_keyword key))
                  || key = "required"
                  || List.mem key Schema_json.annotations)
                fields
          | _ -> false)
        branches
  | _ -> false

let check graph =
  let nodes = Hashtbl.create 32 and visited = Hashtbl.create 32 in
  List.iter
    (fun (node : Reference_graph.node) -> Hashtbl.add nodes node.location node)
    (Reference_graph.nodes graph);
  (* Enum/negation at this instance can constrain complete descendant values.
     Ordinary positive branch composition does not by itself make an independent
     child integer lexically ambiguous. Follow same-instance references too. *)
  let scope_sensitive start =
    let seen = Hashtbl.create 16 in
    let rec scan path =
      if Hashtbl.mem seen path then false
      else (
        Hashtbl.add seen path ();
        let node = Hashtbl.find nodes path in
        match node.reference with
        | Some target -> scan target
        | None ->
            (match node.source with
             | `Assoc fields -> List.mem_assoc "enum" fields || List.mem_assoc "not" fields
             | _ -> false)
            || List.exists (fun (edge : Reference_graph.edge) ->
                edge.step = Same_instance && scan edge.target) node.edges)
    in scan start
  in
  let rec visit path inherited sticky =
    if not (Hashtbl.mem visited (path, inherited, sticky)) then (
      Hashtbl.add visited (path, inherited, sticky) ();
      let node = Hashtbl.find nodes path in
      match node.reference with
      | Some target -> visit target inherited sticky
      | None ->
          let ancestor_sensitive = sticky in
          let sticky = sticky || scope_sensitive path in
          let sensitive =
            match node.source with
            | `Assoc fields ->
                let sensitive =
                  inherited || sticky
                  || List.exists
                       (fun (key, value) ->
                         List.mem key [ "anyOf"; "oneOf" ]
                            && not (presence_only value))
                       fields
                in
                let integer =
                  match List.assoc_opt "type" fields with
                  | Some (`String "integer") -> true
                  | Some (`List types) -> List.mem (`String "integer") types
                  | _ -> false
                in
                let direct_integer_enum =
                  not inherited && not ancestor_sensitive
                  && List.assoc_opt "type" fields = Some (`String "integer")
                  && List.mem_assoc "enum" fields
                  && not (List.exists (fun key -> List.mem_assoc key fields)
                            [ "not"; "allOf"; "anyOf"; "oneOf" ])
                in
                if integer && sensitive && not direct_integer_enum then
                  fail Unsupported_dialect (path ^ "/type")
                    "Draft-04 integer lexical semantics in finite or composed domains pending";
                sensitive
            | _ -> inherited
          in
          List.iter
            (fun (edge : Reference_graph.edge) ->
              visit edge.target (edge.step = Same_instance && sensitive) sticky)
            node.edges)
  in
  visit "#" false false
