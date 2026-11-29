type disposition = Impossible | Forbidden | Optional | Required
type partition = { controller : string; member : string;
                   cells : (Json.t option * disposition) list }
type formula = Constant of bool | Property of string * Schema.t | Present of string
             | And of formula list | Or of formula list | One of formula list
             | Not of formula | If of formula * formula * formula
exception Unsupported

let allowed names keys = List.for_all (fun key -> List.mem key (names @ Schema_json.annotations)) keys
let rec parse = function
  | Schema.True -> Constant true | Schema.False -> Constant false
  | Schema.Reference _ -> raise Unsupported
  | Schema.Assertions fields ->
      if not (allowed ["type"; "properties"; "required"; "allOf"; "anyOf"; "oneOf";
                       "not"; "if"; "then"; "else"] fields.keys)
         || (fields.types <> None && fields.types <> Some (Schema.Single Schema.Object))
      then raise Unsupported;
      let properties = List.map (fun (name, predicate) ->
          (match predicate with
           | Schema.True | Schema.False -> ()
           | Schema.Assertions p when allowed ["type"; "const"; "enum"] p.keys -> ()
           | _ -> raise Unsupported);
          Property (name, predicate)) fields.properties in
      let applicators = List.map (fun (kind, branches) ->
          let children = List.map parse branches in
          match kind with Schema.All_of -> And children | Schema.Any_of -> Or children
                        | Schema.One_of -> One children) fields.applicators in
      let conditional = match fields.condition with None -> [] | Some guard ->
          [If (parse guard, parse (Option.value fields.consequent ~default:Schema.True),
               parse (Option.value fields.alternative ~default:Schema.True))] in
      And (properties @ List.map (fun name -> Present name) fields.required @ applicators
           @ conditional @ (match fields.negated with None -> [] | Some sub -> [Not (parse sub)]))

let partition fields =
  try
    if fields.Schema.types <> Some (Schema.Single Schema.Object) then raise Unsupported;
    let expression = match fields.Schema.applicators with
      | [kind, branches] -> parse (Schema.Assertions
          { Schema.empty with keys = [Schema.applicator_name kind]; applicators = [kind, branches] })
      | _ -> raise Unsupported in
    let rec names = function
      | Constant _ -> [], [] | Property (name, _) -> [name], [] | Present name -> [], [name]
      | Not child -> names child
      | If (a,b,c) -> names (And [a;b;c])
      | And children | Or children | One children ->
          List.fold_left (fun (p,r) child -> let q,s = names child in p@q,r@s) ([],[]) children in
    let properties, required = names expression in
    let controller = match List.sort_uniq compare properties with [name] -> name | _ -> raise Unsupported in
    let member = match List.sort_uniq compare (List.filter ((<>) controller) required) with
      | [name] -> name | _ -> raise Unsupported in
    let source = match List.assoc_opt controller fields.properties with
      | Some (Schema.Assertions source) -> source | _ -> raise Unsupported in
    let values = match source.const, source.enum with
      | Some value, _ -> [value] | None, Some values -> values | _ -> raise Unsupported in
    if List.exists (function `Assoc _ | `List _ -> true | _ -> false) values then raise Unsupported;
    let matches predicate value =
      try ignore (Finite_literal.compile "#/presence-partition" predicate [value]); true with
      | Diagnostic.Failure_code (Diagnostic.Unsatisfiable_schema, _, _) -> false in
    let values = List.filter (matches (Schema.Assertions source)) values in
    let choices = (if List.mem controller fields.required then [] else [None])
                  @ List.map Option.some values in
    let rec evaluate choice present = function
      | Constant value -> value
      | Property (_, predicate) -> (match choice with None -> true | Some value -> matches predicate value)
      | Present name -> if name = controller then Option.is_some choice else present
      | Not child -> not (evaluate choice present child)
      | And children -> List.for_all (evaluate choice present) children
      | Or children -> List.exists (evaluate choice present) children
      | One children -> List.length (List.filter (evaluate choice present) children) = 1
      | If (guard, yes, no) -> evaluate choice present (if evaluate choice present guard then yes else no) in
    let cells = List.map (fun choice -> choice,
        match evaluate choice false expression, evaluate choice true expression with
        | false,false -> Impossible | true,false -> Forbidden
        | true,true -> Optional | false,true -> Required) choices in
    Some {controller; member; cells}
  with Unsupported -> None
