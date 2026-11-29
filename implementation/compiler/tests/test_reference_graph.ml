let graph text = Resolve.reference_graph (Json.from_string text)

let recursive graph =
  Reference_graph.components graph
  |> List.filter (fun (component : Reference_graph.component) ->
      component.recursive)

let count graph = List.length (Reference_graph.nodes graph)

let () =
  let self = graph {|{"$ref":"#"}|} in
  assert (count self = 1);
  assert (Reference_graph.zero_progress_cycles self = [ [ "#" ] ]);
  let optional =
    graph {|{
    "type":"object", "properties":{"next":{"$ref":"#"}}
  }|}
  in
  assert (count optional = 2);
  assert (List.length (recursive optional) = 1);
  assert (Reference_graph.zero_progress_cycles optional = []);
  (* Required children change productivity, not structural progress. The graph
     intentionally does not claim that this has a finite witness. *)
  let required =
    graph
      {|{
    "type":"object", "properties":{"next":{"$ref":"#"}}, "required":["next"]
  }|}
  in
  assert (count required = 2);
  assert (Reference_graph.zero_progress_cycles required = []);
  let mutual =
    graph
      {|{
    "$ref":"#/$defs/a",
    "$defs":{
      "a":{"type":"array","items":{"$ref":"#/$defs/b"}},
      "b":{"type":"object","properties":{"child":{"$ref":"#/$defs/a"}}}
    }
  }|}
  in
  assert (count mutual = 5);
  assert (List.length (recursive mutual) = 1);
  assert (Reference_graph.zero_progress_cycles mutual = []);
  let alias_cycle =
    graph
      {|{
    "$ref":"#/$defs/a",
    "$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}}
  }|}
  in
  assert (
    Reference_graph.zero_progress_cycles alias_cycle
    = [ [ "#/$defs/a"; "#/$defs/b" ] ]);
  let conditional = graph {|{"if":{"$ref":"#"},"then":{"const":true}}|} in
  assert (List.length (Reference_graph.zero_progress_cycles conditional) = 1);
  (* A child edge does not excuse a second same-instance cycle in the SCC. *)
  let mixed =
    graph {|{"anyOf":[{"$ref":"#"}],"properties":{"next":{"$ref":"#"}}}|}
  in
  assert (List.length (Reference_graph.zero_progress_cycles mixed) = 1);
  let opaque =
    graph {|{"const":{"$ref":"#"},"$defs":{"unused":{"$ref":"#/missing"}}}|}
  in
  assert (count opaque = 1);
  assert (recursive opaque = []);
  let shared =
    graph
      {|{
    "$defs":{"%x":{"$anchor":"target","type":"string"}},
    "properties":{"a":{"$ref":"#target"},"b":{"$ref":"#/$defs/%25x"}}
  }|}
  in
  assert (count shared = 4);
  assert (recursive shared = []);
  let modern =
    Json.from_string
      {|{"$ref":"#/$defs/x","not":{"$ref":"#"},"$defs":{"x":{"const":true}}}|}
  in
  assert (
    List.length
      (Reference_graph.zero_progress_cycles (Resolve.reference_graph modern))
    = 1);
  assert (
    Reference_graph.zero_progress_cycles
      (Resolve.reference_graph ~draft7:true modern)
    = []);
  (* Repeated references share a target; graph size does not follow path count. *)
  let definitions =
    List.init 30 (fun index ->
        let child =
          if index = 29 then `Assoc [ ("type", `String "string") ]
          else
            `Assoc
              [ ("$ref", `String ("#/$defs/n" ^ string_of_int (index + 1))) ]
        in
        ( "n" ^ string_of_int index,
          `Assoc
            [ ("properties", `Assoc [ ("left", child); ("right", child) ]) ] ))
  in
  let diamond =
    Resolve.reference_graph
      (`Assoc [ ("$ref", `String "#/$defs/n0"); ("$defs", `Assoc definitions) ])
  in
  assert (count diamond = 91);
  assert (recursive diamond = [])
