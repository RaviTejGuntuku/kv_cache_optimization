open Diagnostic

type step = Same_instance | Child_instance
type edge = { target : string; step : step }

type node = {
  location : string;
  source : Json.t;
  reference : string option;
  edges : edge list;
}

type component = { locations : string list; recursive : bool }
type t = { nodes : node list }

let nodes graph = graph.nodes

let build ?(tuple_items = false) ~legacy ~check ~resolve root =
  let visited = Hashtbl.create 32 in
  let rec visit location source =
    if not (Hashtbl.mem visited location) then (
      check location source;
      (* Reserve the location before following edges, including back edges. *)
      Hashtbl.add visited location
        { location; source; reference = None; edges = [] };
      let edges = ref [] and reference_target = ref None in
      let child target step schema =
        edges := { target; step } :: !edges;
        visit target schema
      in
      (match source with
      | `Assoc fields ->
          let reference = List.assoc_opt "$ref" fields in
          (match reference with
          | Some (`String value) ->
              let target, schema = resolve location value in
              reference_target := Some target;
              child target Same_instance schema
          | Some _ -> fail Invalid_schema location "Reference must be a string"
          | None -> ());
          if not (legacy && Option.is_some reference) then
            List.iter
              (fun (key, value) ->
                let at = location ^ "/" ^ Schema_json.escape key in
                if
                  List.mem key
                    [ "properties"; "patternProperties"; "dependentSchemas" ]
                then
                  List.iter
                    (fun (name, schema) ->
                      child
                        (at ^ "/" ^ Schema_json.escape name)
                        (if key = "dependentSchemas" then Same_instance
                         else Child_instance)
                        schema)
                    (Schema_json.fields at value)
                else if
                  List.mem key [ "allOf"; "anyOf"; "oneOf"; "prefixItems" ]
                then
                  List.iteri
                    (fun index schema ->
                      child
                        (at ^ "/" ^ string_of_int index)
                        (if key = "prefixItems" then Child_instance
                         else Same_instance)
                        schema)
                    (Json.Util.to_list value)
                else if
                  (legacy || tuple_items) && key = "items"
                  && match value with `List _ -> true | _ -> false
                then
                  List.iteri
                    (fun index schema ->
                      child
                        (at ^ "/" ^ string_of_int index)
                        Child_instance schema)
                    (Json.Util.to_list value)
                else if (legacy || tuple_items) && key = "additionalItems"
                        && (match List.assoc_opt "items" fields with Some (`List _) -> true | _ -> false)
                then child at Child_instance value
                else if List.mem key [ "if"; "then"; "else"; "not" ] then
                  child at Same_instance value
                else if
                  List.mem key
                    [
                      "items";
                      "contains";
                      "additionalProperties";
                      "unevaluatedProperties";
                      "unevaluatedItems";
                      "propertyNames";
                    ]
                then child at Child_instance value)
              fields
      | `Bool _ -> ()
      | _ -> fail Invalid_schema location "Expected object or boolean schema");
      Hashtbl.replace visited location
        {
          location;
          source;
          reference = !reference_target;
          edges = List.rev !edges;
        })
  in
  visit "#" root;
  {
    nodes =
      Hashtbl.fold (fun _ node acc -> node :: acc) visited []
      |> List.sort (fun a b -> String.compare a.location b.location);
  }

(* Tarjan's algorithm. Each schema location and evaluation edge is visited once.
   Sorting only stabilizes diagnostics; it does not affect component membership. *)
let strongly_connected keep graph =
  let by_location = Hashtbl.create (List.length graph.nodes) in
  List.iter (fun node -> Hashtbl.add by_location node.location node) graph.nodes;
  let indices = Hashtbl.create 32 and low = Hashtbl.create 32 in
  let active = Hashtbl.create 32 in
  let stack = Stack.create () in
  let next = ref 0 and result = ref [] in
  let rec visit location =
    let index = !next in
    incr next;
    Hashtbl.add indices location index;
    Hashtbl.add low location index;
    Hashtbl.replace active location true;
    Stack.push location stack;
    let node = Hashtbl.find by_location location in
    List.iter
      (fun edge ->
        if keep edge then
          if not (Hashtbl.mem indices edge.target) then (
            visit edge.target;
            Hashtbl.replace low location
              (min (Hashtbl.find low location) (Hashtbl.find low edge.target)))
          else if Hashtbl.find_opt active edge.target = Some true then
            Hashtbl.replace low location
              (min
                 (Hashtbl.find low location)
                 (Hashtbl.find indices edge.target)))
      node.edges;
    if Hashtbl.find low location = index then (
      let members = ref [] and done_ = ref false in
      while not !done_ do
        let member = Stack.pop stack in
        Hashtbl.replace active member false;
        members := member :: !members;
        done_ := member = location
      done;
      let recursive =
        List.length !members > 1
        || List.exists
             (fun edge -> keep edge && edge.target = location)
             node.edges
      in
      result :=
        { locations = List.sort String.compare !members; recursive } :: !result)
  in
  List.iter
    (fun node ->
      if not (Hashtbl.mem indices node.location) then visit node.location)
    graph.nodes;
  List.sort (fun a b -> compare a.locations b.locations) !result

let components graph = strongly_connected (fun _ -> true) graph

let zero_progress_cycles graph =
  strongly_connected (fun edge -> edge.step = Same_instance) graph
  |> List.filter_map (fun component ->
      if component.recursive then Some component.locations else None)
