type t = { by_length : int array; saturation : int }

let compute ?max_bytes ~saturation (dfa : Regular_language.dfa) =
  if saturation <= 0 then invalid_arg "Capacity saturation must be positive";
  let maximum =
    match (max_bytes, Regular_language.maximum_bytes dfa) with
    | Some limit, _ when limit < 0 -> invalid_arg "Negative capacity byte limit"
    | Some limit, Some maximum -> min limit maximum
    | Some limit, None -> limit
    | None, Some maximum -> maximum
    | None, None ->
        invalid_arg "Unbounded capacity needs an explicit byte limit"
  in
  let add a b = if b >= saturation - a then saturation else a + b in
  (* Different byte labels leading to the same state contribute equally. Keep
     their multiplicity instead of traversing all 256 labels at every length. *)
  let transitions =
    Array.map
      (fun row ->
        let counts = Hashtbl.create 16 in
        Array.iter
          (fun target ->
            if target >= 0 then
              Hashtbl.replace counts target
                (1 + Option.value (Hashtbl.find_opt counts target) ~default:0))
          row;
        Hashtbl.fold (fun target count edges -> (target, count) :: edges) counts []
        |> List.sort compare |> Array.of_list)
      dfa.transitions
  in
  let add_multiple accumulated count multiplicity =
    if count > (saturation - accumulated) / multiplicity then saturation
    else accumulated + (count * multiplicity)
  in
  let current = ref (Array.make (Array.length dfa.transitions) 0) in
  let next = ref (Array.make (Array.length dfa.transitions) 0) in
  !current.(0) <- 1;
  if maximum >= Sys.max_array_length then
    Diagnostic.fail Diagnostic.Resource_profile_unavailable "#"
      "Capacity histogram exceeds the backend array representation";
  let by_length = Array.make (maximum + 1) 0 in
  for length = 0 to maximum do
    Array.iteri
      (fun state count ->
        if dfa.accepting.(state) then
          by_length.(length) <- add by_length.(length) count)
      !current;
    if length < maximum then (
      Array.fill !next 0 (Array.length !next) 0;
      Array.iteri
        (fun state count ->
          if count > 0 then
            Array.iter
              (fun (target, multiplicity) ->
                !next.(target) <-
                  add_multiple !next.(target) count multiplicity)
              transitions.(state))
        !current;
      let previous = !current in
      current := !next;
      next := previous)
  done;
  { by_length; saturation }

let minimum_cost capacity ~used_by_length ~count =
  if Array.length used_by_length <> Array.length capacity.by_length then
    invalid_arg "Capacity/exclusion histogram length mismatch";
  let used = Array.fold_left ( + ) 0 used_by_length in
  if
    count < 0
    || count > capacity.saturation / 2
    || used > capacity.saturation / 2
  then invalid_arg "Capacity query exceeds its saturation contract";
  let remaining = ref count and cost = ref Z.zero in
  Array.iteri
    (fun length available ->
      let excluded = used_by_length.(length) in
      if excluded < 0 || excluded > available then
        invalid_arg "Invalid exclusion count";
      let take = min !remaining (available - excluded) in
      remaining := !remaining - take;
      cost := Z.add !cost (Z.mul (Z.of_int take) (Z.of_int length)))
    capacity.by_length;
  if !remaining = 0 then Some !cost else None


let minimum_length_for ~count (dfa : Regular_language.dfa) =
  if count <= 0 then Some 0 else
  let add a b = if b >= count - a then count else a + b in
  let current = ref (Array.make (Array.length dfa.transitions) 0) in
  !current.(0) <- 1;
  let length = ref 0 and total = ref 0 and found = ref None in
  let maximum = Regular_language.maximum_bytes dfa in
  let active = ref true in
  while !active do
    Array.iteri (fun state n ->
        if dfa.accepting.(state) then total := add !total n) !current;
    if !total >= count then (found := Some !length; active := false)
    else if maximum = Some !length then active := false
    else (
      let next = Array.make (Array.length !current) 0 in
      Array.iteri (fun state n -> if n > 0 then
          Array.iter (fun target -> if target >= 0 then
              next.(target) <- add next.(target) n) dfa.transitions.(state)) !current;
      if Array.for_all ((=) 0) next then active := false
      else (current := next; length := Checked_size.add !length 1))
  done;
  !found
