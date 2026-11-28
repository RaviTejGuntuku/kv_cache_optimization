type object_keys = All_keys | Named_keys of string list | Unknown_keys

let join left right = match left, right with
  | All_keys, _ | _, All_keys -> All_keys
  | Unknown_keys, _ | _, Unknown_keys -> Unknown_keys
  | Named_keys left, Named_keys right -> Named_keys (List.sort_uniq String.compare (left @ right))

let rec object_keys = function
  | Schema.True | Schema.False -> Named_keys []
  | Schema.Reference _ -> Unknown_keys
  | Schema.Assertions fields ->
      if Option.is_some fields.additional_properties || Option.is_some fields.unevaluated_properties then
        All_keys
      else
        let local =
          if fields.pattern_properties <> [] || Option.is_some fields.condition
             || Schema.has "dependentSchemas" fields then Unknown_keys
          else Named_keys (List.map fst fields.properties)
        in
        List.fold_left (fun evaluated (kind, branches) ->
            let child = match kind with
              | Schema.All_of -> List.fold_left (fun result branch -> join result (object_keys branch))
                  (Named_keys []) branches
              | Schema.Any_of | Schema.One_of -> Unknown_keys
            in join evaluated child) local fields.applicators

type array_items = All_items | Prefix_items of int | Unknown_items

let join_items left right = match left, right with
  | All_items, _ | _, All_items -> All_items
  | Unknown_items, _ | _, Unknown_items -> Unknown_items
  | Prefix_items left, Prefix_items right -> Prefix_items (max left right)

let rec array_items = function
  | Schema.True | Schema.False -> Prefix_items 0
  | Schema.Reference _ -> Unknown_items
  | Schema.Assertions fields ->
      if Option.is_some fields.items || Option.is_some fields.unevaluated_items then All_items
      else
        let matching = match fields.contains with
          | None | Some Schema.False -> Prefix_items 0
          | Some Schema.True -> All_items
          | Some (Schema.Assertions predicate)
            when List.for_all (fun key -> List.mem key Schema_json.annotations) predicate.keys -> All_items
          | _ -> Unknown_items
        in
        let local =
          if Option.is_some fields.condition || Schema.has "dependentSchemas" fields then Unknown_items
          else Prefix_items (List.length fields.prefix_items)
        in
        List.fold_left (fun evaluated (kind, branches) ->
            let child = match kind with
              | Schema.All_of -> List.fold_left (fun result branch -> join_items result (array_items branch))
                  (Prefix_items 0) branches
              | Schema.Any_of | Schema.One_of -> Unknown_items
            in join_items evaluated child) (join_items local matching) fields.applicators
