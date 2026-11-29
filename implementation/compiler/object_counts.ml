(* Exact suffix costs, indexed by the next slot and emitted property count.
   Field costs exclude commas; table costs include them but exclude braces. *)
let compile ~minimum ~maximum fields =
  let fields = Array.of_list fields in
  let count = Array.length fields in
  let costs = Array.make_matrix (count + 1) (count + 1) (-1) in
  for emitted = minimum to min maximum count do
    costs.(count).(emitted) <- 0
  done;
  for i = count - 1 downto 0 do
    let required, field_cost = fields.(i) in
    for emitted = 0 to count do
      let omit = if required then -1 else costs.(i + 1).(emitted) in
      let include_ =
        if emitted >= maximum || emitted >= count
           || costs.(i + 1).(emitted + 1) < 0 then -1
        else field_cost + (if emitted = 0 then 0 else 1)
             + costs.(i + 1).(emitted + 1)
      in
      costs.(i).(emitted) <-
        if omit < 0 then include_
        else if include_ < 0 then omit else min omit include_
    done
  done;
  Array.to_list (Array.map Array.to_list costs)
