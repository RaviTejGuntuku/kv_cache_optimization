(** A conditional's semantic decision must precede its consequences on the wire.
    Reordering changes serialization only; it never selects a branch or field. *)
let first name key values =
  let selected, rest = List.partition (fun value -> key value = name) values in
  selected @ rest

let record controller (record : Plan.object_plan) =
  let old = record.slots in
  let slots = first controller (fun (slot : Plan.slot) -> slot.name) old in
  let index name =
    let rec find i = function
      | [] -> assert false
      | (slot : Plan.slot) :: rest -> if slot.name = name then i else find (i + 1) rest
    in find 0 slots
  in
  let slots = List.map (fun (slot : Plan.slot) ->
      { slot with requires = Option.map
          (List.map (fun i -> index (List.nth old i).name)) slot.requires }) slots in
  { record with slots }

let rec apply controller (plan : Plan.t) =
  let node = match plan.node with
    | Plan.Object fields -> Plan.Object (record controller fields)
    | Plan.Counted_object counted ->
        let record = record controller counted.record in
        let fields = List.map (fun (slot : Plan.slot) ->
            (slot.required, Checked_size.add (String.length (Json.canonical_string slot.name))
                (Checked_size.add 1 slot.plan.min_bytes))) record.slots in
        let completion_costs = Object_counts.compile
            ~minimum:counted.minimum_properties ~maximum:counted.maximum_properties fields in
        Plan.Counted_object { counted with record; completion_costs }
    | Plan.Dictionary dictionary -> Plan.Dictionary { dictionary with
        required_keys = first controller fst dictionary.required_keys }
    | Plan.Union branches -> Plan.Union (Plan.Nonempty.map
        (fun (branch : Plan.branch) -> { branch with alternative = apply controller branch.alternative }) branches)
    | Plan.Dispatch dispatch -> Plan.Dispatch { dispatch with branches = Plan.Nonempty.map
        (fun (branch : Plan.dispatch_branch) ->
          { branch with continuation = apply controller branch.continuation }) dispatch.branches }
    | Plan.Call body -> Plan.Call (apply controller body)
    | Plan.Object_merge parts ->
        let owned, rest = List.partition
            (fun (part : Plan.object_component) -> List.mem controller part.owned_keys) parts in
        Plan.Object_merge (List.map (fun (part : Plan.object_component) ->
            { part with body = apply controller part.body }) owned @ rest)
    | Plan.Literal_choices values -> Plan.Literal_choices (Plan.Nonempty.map (function
        | Literal_value.Object fields -> Literal_value.Object (first controller fst fields)
        | value -> value) values)
    | node -> node
  in
  Plan.make node
