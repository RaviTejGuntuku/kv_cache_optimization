type t = {
  matching_prefix : int array;
  other_prefix : int array;
  cost_by_count : int option array;
}

let prefixes ~max_items ~max_bytes capacity =
  let costs = ref [ 0 ] and count = ref 0 and cost = ref 0 in
  let active = ref true in
  Option.iter
    (fun (capacity : Finite_capacity.t) ->
      if capacity.saturation < max_items then
        invalid_arg "Distinct_costs: insufficient capacity saturation";
      Array.iteri
        (fun length available ->
          let available =
            if !active then min available (max_items - !count) else 0
          in
          for _ = 1 to available do
            if length <= max_bytes - !cost then (
              incr count;
              cost := !cost + length;
              costs := !cost :: !costs)
            else if !Diagnostic.schema_preserving then
              Diagnostic.fail Diagnostic.Resource_profile_unavailable "#"
                "Distinct value costs exceed the native representation"
            else active := false
          done)
        capacity.by_length)
    capacity;
  Array.of_list (List.rev !costs)

let compile ~max_items ~max_bytes ~min_contains ~max_contains ~matching ~other =
  if max_items < 0 || max_bytes < 0 || min_contains < 0 || max_contains < 0 then
    invalid_arg "Distinct_costs: negative bound";
  let matching_prefix = prefixes ~max_items ~max_bytes matching
  and other_prefix = prefixes ~max_items ~max_bytes other in
  let cost_by_count = Array.make (max_items + 1) None in
  let matching_limit = min max_contains (Array.length matching_prefix - 1)
  and other_limit = Array.length other_prefix - 1 in
  (if min_contains <= min max_items matching_limit then
     let m = ref min_contains and u = ref 0 in
     let active = ref true in
     while !active do
       let count = !m + !u in
       let punctuation = 2 + max 0 (count - 1) in
       let left = matching_prefix.(!m) and right = other_prefix.(!u) in
       if
         punctuation > max_bytes
         || left > max_bytes - punctuation
         || right > max_bytes - punctuation - left
       then (
         if !Diagnostic.schema_preserving then
           Diagnostic.fail Diagnostic.Resource_profile_unavailable "#"
             "Distinct collection costs exceed the native representation";
         active := false)
       else (
         cost_by_count.(count) <- Some (punctuation + left + right);
         if count = max_items then active := false
         else
           match (!m < matching_limit, !u < other_limit) with
           | false, false -> active := false
           | true, false -> incr m
           | false, true -> incr u
           | true, true ->
               let matching_cost = matching_prefix.(!m + 1) - left
               and other_cost = other_prefix.(!u + 1) - right in
               if matching_cost <= other_cost then incr m else incr u)
     done);
  { matching_prefix; other_prefix; cost_by_count }
