type component = { names : string list; open_keys : bool; schema : Schema.t }
exception Interacting

let allowed extra fields =
  List.for_all (fun key -> List.mem key (extra @ Schema_json.annotations)) fields.Schema.keys

let object_consequence = function
  | Some (Schema.Assertions fields) ->
      (match fields.negated with
       | Some (Schema.Assertions excluded)
         when allowed [ "required" ] excluded ->
           (match excluded.required with
            | [ name ] -> Some (Schema.Assertions
                (Schema.with_keys [ "properties" ]
                   (Schema.without [ "not" ] { fields with negated = None;
                     properties = (name, Schema.False) :: List.remove_assoc name fields.properties })))
            | _ -> Some (Schema.Assertions fields))
       | _ -> Some (Schema.Assertions fields))
  | other -> other

let partition (parent : Schema.assertions) =
  try
    let branches = match parent.applicators with
      | [ Schema.All_of, (_ :: _ :: _ as branches) ] -> branches
      | _ -> raise Interacting in
    if parent.types <> Some (Schema.Single Schema.Object)
       || not (allowed [ "type"; "properties"; "required"; "additionalProperties";
                          "allOf"; "$schema" ] parent) then raise Interacting;
    let groups = List.map (function
        | Schema.Assertions branch when allowed [ "if"; "then"; "else" ] branch ->
            let branch = { branch with consequent = object_consequence branch.consequent;
                                      alternative = object_consequence branch.alternative } in
            let guard = match branch.condition with
              | Some (Schema.Assertions guard) -> guard | _ -> raise Interacting in
            let controller = match guard.properties, guard.required with
              | [ name, _ ], _ -> name
              | [], [ name ] -> name
              | _ -> raise Interacting in
            if not (allowed [ "type"; "properties"; "required" ] guard)
               || List.exists ((<>) controller) guard.required then raise Interacting;
            let affected = function
              | None | Some Schema.True | Some Schema.False -> []
              | Some (Schema.Assertions fields)
                when allowed [ "properties"; "required"; "type" ] fields
                  && (fields.types = None || fields.types = Some (Schema.Single Schema.Object)) ->
                  List.map fst fields.properties @ fields.required
              | _ -> raise Interacting in
            let targets = affected branch.consequent @ affected branch.alternative in
            if List.mem controller targets then raise Interacting;
            List.sort_uniq String.compare (controller :: targets), branch
        | _ -> raise Interacting) branches in
    let owned = List.concat_map fst groups in
    if List.length owned <> List.length (List.sort_uniq String.compare owned) then raise Interacting;
    let base = Schema.without [ "allOf" ] { parent with applicators = [] } in
    let extra = Option.value base.additional_properties ~default:Schema.True in
    let project names =
      let properties = List.map (fun name -> name,
          Option.value (List.assoc_opt name base.properties) ~default:extra) names in
      Schema.with_keys [ "properties"; "required"; "additionalProperties" ]
        { base with properties;
          required = List.filter (fun name -> List.mem name names) base.required;
          additional_properties = Some Schema.False } in
    let parts = List.map (fun (names, (branch : Schema.assertions)) ->
        let projected = project names in
        { names; open_keys = false; schema = Schema.Assertions
            (Schema.with_keys [ "if"; "then"; "else" ]
              { projected with condition = branch.condition; consequent = branch.consequent;
                               alternative = branch.alternative }) }) groups in
    let remaining = List.filter (fun name -> not (List.mem name owned))
        (List.sort_uniq String.compare (List.map fst base.properties @ base.required)) in
    let rest = project remaining in
    let rest = { rest with additional_properties = base.additional_properties;
                  properties = rest.properties @ List.map (fun name -> name, Schema.False) owned } in
    Some (parts @ [{ names = remaining; open_keys = extra <> Schema.False;
                     schema = Schema.Assertions rest }])
  with Interacting -> None
