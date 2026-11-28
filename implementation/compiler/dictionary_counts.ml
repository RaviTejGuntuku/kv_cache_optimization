open Diagnostic

let compile ~path ~max_bytes ~minimum ~maximum (dictionary : Plan.dictionary_plan) =
  let required = List.length dictionary.required_keys in
  if minimum > maximum || required > maximum then
    fail Unsatisfiable_schema path "Object property bounds contradict required keys";
  (* Even an empty key and one-byte value need five bytes with punctuation. *)
  let maximum = min maximum (max 0 ((max_bytes - 1) / 5)) in
  let minimum = max minimum required in
  if minimum > maximum then
    fail No_instance_within_limits path "Object property minimum exceeds output budget";
  let saturation = max 2 (2 * maximum) in
  let capacities = List.map (fun (domain : Plan.dictionary_domain) ->
      Finite_capacity.compute ~max_bytes ~saturation domain.key_language.automaton)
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
  let histogram = Array.make (max_bytes + 1) 0 in
  List.iter2 (fun (domain : Plan.dictionary_domain) (capacity, used) ->
      Array.iteri (fun length count ->
          let cost = length + 1 + domain.value_plan.min_bytes in
          if cost <= max_bytes then
            histogram.(cost) <- min saturation (histogram.(cost) + count - used.(length)))
        capacity.Finite_capacity.by_length)
      dictionary.domains (List.combine capacities used);
  let remaining = ref (minimum - required) and optional_cost = ref 0 in
  Array.iteri (fun cost count ->
      let take = min !remaining count in
      remaining := !remaining - take;
      optional_cost := !optional_cost + take * cost) histogram;
  let minimum_bytes = 2 + max 0 (minimum - 1) + required_cost + !optional_cost in
  if !remaining > 0 || minimum_bytes > max_bytes then
    fail No_instance_within_limits path "Insufficient distinct keys or bytes for property minimum";
  { Plan.minimum_keys = minimum; maximum_keys = maximum;
    saturation; capacities; minimum_bytes }
