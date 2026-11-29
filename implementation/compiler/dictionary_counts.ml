let ( + ) = Checked_size.add
let ( * ) = Checked_size.mul

open Diagnostic

let compile ?key_bytes ~path ~max_bytes ~minimum ~maximum (dictionary : Plan.dictionary_plan) =
  let required = List.length dictionary.required_keys in
  if minimum > maximum || required > maximum then
    fail Unsatisfiable_schema path "Object property bounds contradict required keys";
  (* Even an empty key and one-byte value need five bytes with punctuation. *)
  if !Diagnostic.schema_preserving && maximum > max 0 ((max_bytes - 1) / 5) then
    fail Resource_profile_unavailable path "Property maximum exceeds the cost representation";
  let maximum = min maximum (max 0 ((max_bytes - 1) / 5)) in
  let minimum = max minimum required in
  if minimum > maximum then
    fail No_instance_within_limits path "Object property minimum exceeds output budget";
  let saturation = max 2 (2 * maximum) in
  let capacities = List.map (fun (domain : Plan.dictionary_domain) ->
      let bound = if not !Diagnostic.schema_preserving then max_bytes else
        match Regular_language.maximum_bytes domain.key_language.automaton with
        | Some finite -> finite
        | None ->
            (* Determine a sufficient capacity bound from the actual language,
               while preserving the full declared profile and required keys. *)
            let witness_bound = Option.value
                (Finite_capacity.minimum_length_for ~count:saturation domain.key_language.automaton)
                ~default:domain.key_language.min_bytes in
            let required_bound = List.fold_left (fun n (name, _) ->
                max n (String.length (Json.canonical_string name))) 0 dictionary.required_keys in
            max required_bound (max witness_bound (Option.value key_bytes ~default:0)) in
      Finite_capacity.compute ~max_bytes:bound ~saturation domain.key_language.automaton)
      dictionary.domains in
  let used = List.map (fun capacity -> Array.make (Array.length capacity.Finite_capacity.by_length) 0) capacities in
  let required_cost = List.fold_left (fun total (name, index) ->
      let length = String.length (Json.canonical_string name) in
      let counts = List.nth used index in
      if length >= Array.length counts then
        fail No_instance_within_limits path "Required key exceeds output budget";
      counts.(length) <- counts.(length) + 1;
      total + length + 1 + (List.nth dictionary.domains index).value_plan.min_bytes)
      0 dictionary.required_keys in
  let histogram = Hashtbl.create 32 in
  List.iter2 (fun (domain : Plan.dictionary_domain) (capacity, used) ->
      Array.iteri (fun length count ->
          let cost = length + 1 + domain.value_plan.min_bytes in
          if cost <= max_bytes then
            let previous = Option.value (Hashtbl.find_opt histogram cost) ~default:0 in
            let available = count - used.(length) in
            Hashtbl.replace histogram cost
              (if available >= saturation - previous then saturation else previous + available))
        capacity.Finite_capacity.by_length)
      dictionary.domains (List.combine capacities used);
  let remaining = ref (minimum - required) and optional_cost = ref 0 in
  Hashtbl.fold (fun cost count entries -> (cost, count) :: entries) histogram []
  |> List.sort compare
  |> List.iter (fun (cost, count) ->
      let take = min !remaining count in
      remaining := !remaining - take;
      optional_cost := !optional_cost + take * cost);
  let minimum_bytes = 2 + max 0 (minimum - 1) + required_cost + !optional_cost in
  if !remaining > 0 || minimum_bytes > max_bytes then
    fail No_instance_within_limits path "Insufficient distinct keys or bytes for property minimum";
  { Plan.minimum_keys = minimum; maximum_keys = maximum;
    saturation; capacities; minimum_bytes }
