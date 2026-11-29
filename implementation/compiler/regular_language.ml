(* Exact regular-expression fragment. Unsupported syntax is rejected,
   never translated to a weaker language. The DFA recognizes canonical JSON wire
   spellings; every supported string value has exactly one such spelling. *)
exception Unsupported of string
exception Invalid of string
exception Empty

type dfa = { transitions : int array array; accepting : bool array }

type boundary = Word_boundary | Non_word_boundary | Start_of_input | End_of_input

type expr =
  | Boundary of boundary
  | Epsilon
  | Chars of int list
  | Seq of expr list
  | Alt of expr list
  | Repeat of expr * int * int option
  | Automaton of dfa

let range a b = List.init (max 0 (b - a + 1)) (fun i -> a + i)

let word_characters = range 48 57 @ range 65 90 @ [ 95 ] @ range 97 122

(* ECMA-262 WhiteSpace plus LineTerminator, including Unicode Zs characters.
   https://tc39.es/ecma262/2026/multipage/text-processing.html#sec-characterclassescape *)
let whitespace =
  [
    0x0009;
    0x000a;
    0x000b;
    0x000c;
    0x000d;
    0x0020;
    0x00a0;
    0x1680;
    0x2028;
    0x2029;
    0x202f;
    0x205f;
    0x3000;
    0xfeff;
  ]
  @ range 0x2000 0x200a

module Pattern = struct
  type t =
    | Boundary of boundary
    | Epsilon
    | Chars of int list
    | Except of int list
    | Seq of t list
    | Alt of t list
    | Repeat of t * int * int option
end

(* Finite/cofinite character sets keep class unions and negations symbolic.
   No Unicode-wide enumeration is needed for complement escapes. *)
module Character_set = struct
  type t = Included of int list | Excluded of int list

  let union a b =
    let difference xs ys = List.filter (fun x -> not (List.mem x ys)) xs in
    match (a, b) with
    | Included xs, Included ys -> Included (List.sort_uniq compare (xs @ ys))
    | Excluded xs, Included ys | Included ys, Excluded xs ->
        Excluded (difference xs ys)
    | Excluded xs, Excluded ys ->
        Excluded (List.filter (fun x -> List.mem x ys) xs)

  let complement = function Included xs -> Excluded xs | Excluded xs -> Included xs
  let expression = function
    (* Surrogate escape endpoints are needed while parsing ranges, but strings
       in the generation profile contain Unicode scalars, not lone surrogates. *)
    | Included xs -> Pattern.Chars (List.filter Uchar.is_valid xs)
    | Excluded xs -> Pattern.Except (List.filter Uchar.is_valid xs)
end

type character_category = Scalars of int list | Other_scalars of int list

let parse pattern =
  let open Pattern in
  let open Character_set in
  let len = String.length pattern in
  let pos = ref 0 and finish = len in
  let peek () = if !pos < finish then Some pattern.[!pos] else None in
  let take () =
    match peek () with
    | None -> raise (Invalid "Unexpected end of pattern")
    | Some c ->
        incr pos;
        c
  in
  let literal c =
    let n = Char.code c in
    if n < 128 then Included [ n ]
    else
      let width =
        if n >= 0xc2 && n <= 0xdf then 2
        else if n >= 0xe0 && n <= 0xef then 3
        else if n >= 0xf0 && n <= 0xf4 then 4
        else raise (Invalid "Malformed UTF-8 pattern literal")
      in
      let start = !pos - 1 in
      if start + width > finish then
        raise (Invalid "Truncated UTF-8 pattern literal");
      let decoded =
        Uutf.String.fold_utf_8
          (fun acc _ scalar -> scalar :: acc)
          []
          (String.sub pattern start width)
      in
      match decoded with
      | [ `Uchar scalar ] ->
          pos := start + width;
          Included [ Uchar.to_int scalar ]
      | _ -> raise (Invalid "Malformed UTF-8 pattern literal")
  in
  let digits = range 48 57 in
  let word = word_characters in
  let hex_digit = function
    | '0' .. '9' as c -> Some (Char.code c - Char.code '0')
    | 'a' .. 'f' as c -> Some (10 + Char.code c - Char.code 'a')
    | 'A' .. 'F' as c -> Some (10 + Char.code c - Char.code 'A')
    | _ -> None
  in
  let hex_at start count =
    if start + count > finish then None
    else
      let rec loop offset value =
        if offset = count then Some value
        else
          match hex_digit pattern.[start + offset] with
          | None -> None
          | Some digit -> loop (offset + 1) ((value * 16) + digit)
      in
      loop 0 0
  in
  let take_hex count =
    match hex_at !pos count with
    | None -> raise (Invalid "Invalid hexadecimal regex escape")
    | Some value ->
        pos := !pos + count;
        value
  in
  let unicode_escape () =
    if peek () = Some '{' then (
      incr pos;
      let rec code_point count value =
        match take () with
        | '}' when count > 0 -> value
        | c -> (
            match hex_digit c with
            | Some digit ->
                let next = (value * 16) + digit in
                if next > 0x10ffff then
                  raise (Invalid "Unicode regex escape exceeds U+10FFFF");
                code_point (count + 1) next
            | None -> raise (Invalid "Invalid Unicode code-point escape"))
      in
      code_point 0 0)
    else
      let first = take_hex 4 in
      (* ECMA-262 combines adjacent fixed-width lead/trail surrogate escapes
         into one atom in Unicode mode, including inside a character class.
         Braced code-point escapes do not participate in this combination. *)
      if
        first >= 0xd800 && first <= 0xdbff
        && !pos + 6 <= finish
        && pattern.[!pos] = '\\'
        && pattern.[!pos + 1] = 'u'
      then
        match hex_at (!pos + 2) 4 with
        | Some second when second >= 0xdc00 && second <= 0xdfff ->
            pos := !pos + 6;
            0x10000 + ((first - 0xd800) * 0x400) + second - 0xdc00
        | _ -> first
      else first
  in
  let escaped ~in_class () =
    match take () with
    | 'd' -> Included digits
    | 'D' -> Excluded digits
    | 'w' -> Included word
    | 'W' -> Excluded word
    | 't' -> Included [ 9 ]
    | 'n' -> Included [ 10 ]
    | 'r' -> Included [ 13 ]
    | 'f' -> Included [ 12 ]
    | 'v' -> Included [ 11 ]
    | 's' -> Included whitespace
    | 'S' -> Excluded whitespace
    | 'b' when in_class -> Included [ 8 ]
    | 'B' ->
        raise
          (Invalid "Non-boundary escape is invalid inside a character class")
    | 'p' | 'P' -> raise (Unsupported "Unicode property escapes pending")
    | '0' .. '9' ->
        raise (Unsupported "Backreferences and numeric escapes pending")
    | 'x' -> Included [ take_hex 2 ]
    | 'u' -> Included [ unicode_escape () ]
    | 'c' -> (
        match take () with
        | ('a' .. 'z' | 'A' .. 'Z') as c -> Included [ Char.code c mod 32 ]
        | _ -> raise (Invalid "Control escape requires an ASCII letter"))
    | c
      when List.mem c
             [
               '^';
               '$';
               '\\';
               '.';
               '*';
               '+';
               '?';
               '(';
               ')';
               '[';
               ']';
               '{';
               '}';
               '|';
               '/';
               '-';
             ] ->
        literal c
    | _ -> raise (Unsupported "Identity escape pending")
  in
  let class_atom () =
    let c = take () in
    if c = '\\' then escaped ~in_class:true () else literal c
  in
  let character_class () =
    let complemented = peek () = Some '^' in
    if complemented then incr pos;
    let rec loop acc =
      match peek () with
      | None -> raise (Invalid "Unclosed character class")
      | Some ']' ->
          incr pos;
          expression (if complemented then complement acc else acc)
      | _ ->
          let first = class_atom () in
          if
            peek () = Some '-' && !pos + 1 < finish && pattern.[!pos + 1] <> ']'
          then (
            incr pos;
            let last = class_atom () in
            match (first, last) with
            | Included [ a ], Included [ b ] when a <= b ->
                loop
                  (union
                     (Included (List.filter Uchar.is_valid (range a b)))
                     acc)
            | _ -> raise (Invalid "Invalid character-class range"))
          else loop (union first acc)
    in
    loop (Included [])
  in
  let natural () =
    let start = !pos in
    while match peek () with Some '0' .. '9' -> true | _ -> false do
      incr pos
    done;
    if start = !pos then raise (Invalid "Expected repetition count");
    try int_of_string (String.sub pattern start (!pos - start))
    with _ -> raise (Unsupported "Repetition count exceeds machine range")
  in
  let rec alternatives () =
    let first = sequence () in
    let rec more acc =
      if peek () = Some '|' then (
        incr pos;
        more (sequence () :: acc))
      else Alt (List.rev acc)
    in
    more [ first ]
  and sequence () =
    let rec loop acc =
      match peek () with
      | None | Some ')' | Some '|' -> (
          match List.rev acc with
          | [] -> Epsilon
          | expressions -> Seq expressions)
      | _ -> loop (quantified () :: acc)
    in
    loop []
  and quantified () =
    let base =
      match take () with
      | '(' ->
          if peek () = Some '?' then (
            incr pos;
            if take () <> ':' then
              raise
                (Unsupported
                   "Only plain and noncapturing groups are implemented"));
          let inside = alternatives () in
          if take () <> ')' then raise (Invalid "Unclosed group");
          inside
      | '[' -> character_class ()
      | '\\' -> (
          match peek () with
          | Some 'b' ->
              incr pos;
              Boundary Word_boundary
          | Some 'B' ->
              incr pos;
              Boundary Non_word_boundary
          | _ -> expression (escaped ~in_class:false ()))
      | '.' -> Except [ 0x0a; 0x0d; 0x2028; 0x2029 ]
      | '^' -> Boundary Start_of_input
      | '$' -> Boundary End_of_input
      | '*' | '+' | '?' | '{' | '}' | ']' ->
          raise (Invalid "Unexpected metacharacter")
      | c -> expression (literal c)
    in
    (match (base, peek ()) with
    | Boundary _, Some ('*' | '+' | '?' | '{') ->
        raise
          (Invalid "A word-boundary assertion cannot be directly quantified")
    | _ -> ());
    let result =
      match peek () with
      | Some '*' ->
          incr pos;
          Repeat (base, 0, None)
      | Some '+' ->
          incr pos;
          Repeat (base, 1, None)
      | Some '?' ->
          incr pos;
          Repeat (base, 0, Some 1)
      | Some '{' ->
          incr pos;
          let lo = natural () in
          let hi =
            match take () with
            | '}' -> Some lo
            | ',' ->
                let hi =
                  if peek () = Some '}' then None else Some (natural ())
                in
                if take () <> '}' then raise (Invalid "Unclosed repetition");
                hi
            | _ -> raise (Invalid "Invalid repetition")
          in
          (match hi with
          | Some n when n < lo -> raise (Invalid "Reversed repetition")
          | _ -> ());
          Repeat (base, lo, hi)
      | _ -> base
    in
    (* Greediness changes match selection, not the accepted language. *)
    if peek () = Some '?' then incr pos;
    result
  in
  let ast = alternatives () in
  (* Preserve the fast path for ordinary whole-pattern outer anchors. Anchors
     in alternatives or groups remain zero-width assertions in the AST. *)
  let start_anchored, end_anchored, ast =
    match ast with
    | Alt [ Seq children ] ->
        let start, children = match children with
          | Boundary Start_of_input :: rest -> true, rest
          | _ -> false, children in
        let finish, reversed = match List.rev children with
          | Boundary End_of_input :: rest -> true, rest
          | reversed -> false, reversed in
        start, finish, Seq (List.rev reversed)
    | _ -> false, false, ast
  in
  if !pos <> finish then raise (Invalid "Unexpected closing group");
  (* JSON Schema patterns search the string. These surrounding scalar languages
     are not dot: a match may have line terminators before or after it. *)
  let surrounding = Repeat (Except [], 0, None) in
  Seq
    ((if start_anchored then [] else [ surrounding ])
    @ [ ast ]
    @ if end_anchored then [] else [ surrounding ])

(* Partition Unicode by all finite predicates mentioned by the pattern. Every
   unmentioned scalar has identical behavior, so one residual category suffices. *)
let partition_pattern pattern =
  let mentioned = ref [] and complemented = ref false and predicates = ref [] in
  let record chars =
    mentioned := chars @ !mentioned;
    let set = Hashtbl.create (List.length chars) in
    List.iter (fun c -> Hashtbl.replace set c ()) chars;
    predicates := set :: !predicates
  in
  let rec collect = function
    | Pattern.Chars chars -> record chars
    | Pattern.Except chars ->
        complemented := true;
        record chars
    | Pattern.Seq children | Pattern.Alt children -> List.iter collect children
    | Pattern.Repeat (child, _, _) -> collect child
    | Pattern.Epsilon -> ()
    | Pattern.Boundary (Word_boundary | Non_word_boundary) ->
        record word_characters;
        complemented := true
    | Pattern.Boundary (Start_of_input | End_of_input) -> ()
  in
  collect pattern;
  let mentioned = List.sort_uniq Int.compare !mentioned in
  let groups = Hashtbl.create 16 in
  List.iter (fun code ->
    let signature = List.map (fun set -> Hashtbl.mem set code) !predicates in
    Hashtbl.replace groups signature
      (code :: Option.value (Hashtbl.find_opt groups signature) ~default:[])) mentioned;
  let groups = Hashtbl.fold (fun _ codes acc -> List.rev codes :: acc) groups []
    |> List.sort (fun a b -> Int.compare (List.hd a) (List.hd b)) in
  let categories =
    Array.of_list
      (List.map (fun codes -> Scalars codes) groups
      @ if !complemented then [ Other_scalars mentioned ] else [])
  in
  let indices accepts =
    Array.to_list
      (Array.mapi
         (fun i category -> if accepts category then Some i else None)
         categories)
    |> List.filter_map Fun.id
  in
  let rec lower = function
    | Pattern.Boundary boundary -> Boundary boundary
    | Pattern.Epsilon -> Epsilon
    | Pattern.Chars chars ->
        Chars
          (indices (function
            | Scalars codes -> List.mem (List.hd codes) chars
            | Other_scalars _ -> false))
    | Pattern.Except chars ->
        Chars
          (indices (function
            | Scalars codes -> not (List.mem (List.hd codes) chars)
            | Other_scalars _ -> true))
    | Pattern.Seq children -> Seq (List.map lower children)
    | Pattern.Alt children -> Alt (List.map lower children)
    | Pattern.Repeat (child, lo, hi) -> Repeat (lower child, lo, hi)
  in
  (categories, lower pattern)

type nfa = {
  mutable size : int;
  assertions : (int, (boundary * int) list) Hashtbl.t;
  edges : (int, (int option * int) list) Hashtbl.t;
}

let make_nfa () =
  { size = 0; edges = Hashtbl.create 32; assertions = Hashtbl.create 8 }

let fresh n =
  let i = n.size in
  n.size <- i + 1;
  i

let edge n a c b =
  Hashtbl.replace n.edges a
    ((c, b) :: Option.value (Hashtbl.find_opt n.edges a) ~default:[])

let rec build n expr =
  let a = fresh n and b = fresh n in
  (match expr with
  | Boundary assertion ->
      Hashtbl.replace n.assertions a
        ((assertion, b)
        :: Option.value (Hashtbl.find_opt n.assertions a) ~default:[])
  | Epsilon -> edge n a None b
  | Chars cs -> List.iter (fun c -> edge n a (Some c) b) cs
  | Automaton dfa ->
      let states =
        Array.init (Array.length dfa.transitions) (fun _ -> fresh n)
      in
      edge n a None states.(0);
      Array.iteri
        (fun q row ->
          Array.iteri
            (fun byte target ->
              if target >= 0 then edge n states.(q) (Some byte) states.(target))
            row;
          if dfa.accepting.(q) then edge n states.(q) None b)
        dfa.transitions
  | Seq es ->
      let last =
        List.fold_left
          (fun prev e ->
            let x, y = build n e in
            edge n prev None x;
            y)
          a es
      in
      edge n last None b
  | Alt es ->
      List.iter
        (fun e ->
          let x, y = build n e in
          edge n a None x;
          edge n y None b)
        es
  | Repeat (e, lo, hi) -> (
      let last = ref a in
      for _ = 1 to lo do
        let x, y = build n e in
        edge n !last None x;
        last := y
      done;
      match hi with
      | None ->
          edge n !last None b;
          let x, y = build n e in
          edge n !last None x;
          edge n y None !last
      | Some upper ->
          for _ = lo + 1 to upper do
            edge n !last None b;
            let x, y = build n e in
            edge n !last None x;
            last := y
          done;
          edge n !last None b));
  (a, b)

let hash_states states =
  List.fold_left (fun hash state -> (hash * 65599) lxor state) 0 states land max_int

module State_sets = Hashtbl.Make (struct
  type t = int list
  let equal = ( = )
  let hash = hash_states
end)

module Boundary_states = Hashtbl.Make (struct
  type t = bool * bool * int list
  let equal = ( = )
  let hash (previous, at_start, states) =
    (hash_states states lxor (if previous then 1 else 0)
     lxor (if at_start then 2 else 0)) land max_int
end)

let determinize ?(alphabet = Array.init 128 Fun.id) n start is_final =
  let columns = Hashtbl.create (Array.length alphabet) in
  Array.iteri (fun column symbol -> Hashtbl.add columns symbol column) alphabet;
  let closure seeds =
    let seen = Hashtbl.create 16 in
    let rec visit q =
      if not (Hashtbl.mem seen q) then (
        Hashtbl.add seen q ();
        List.iter
          (function None, r -> visit r | _ -> ())
          (Option.value (Hashtbl.find_opt n.edges q) ~default:[]))
    in
    List.iter visit seeds;
    List.sort compare (Hashtbl.fold (fun k () xs -> k :: xs) seen [])
  in
  let ids = State_sets.create 32
  and rows = Hashtbl.create 32
  and finals = Hashtbl.create 32
  and queue = Queue.create () in
  let add states =
    match State_sets.find_opt ids states with
    | Some i -> i
    | None ->
        let i = State_sets.length ids in
        State_sets.add ids states i;
        Queue.add (i, states) queue;
        i
  in
  ignore (add (closure [ start ]));
  while not (Queue.is_empty queue) do
    let id, states = Queue.take queue in
    let next = Array.make (Array.length alphabet) [] in
    List.iter
      (fun q ->
        List.iter
          (function
            | Some c, r ->
                let column = Hashtbl.find columns c in
                next.(column) <- r :: next.(column)
            | _ -> ())
          (Option.value (Hashtbl.find_opt n.edges q) ~default:[]))
      states;
    Hashtbl.add rows id
      (Array.map (function [] -> -1 | qs -> add (closure qs)) next);
    Hashtbl.add finals id (List.exists is_final states)
  done;
  {
    transitions = Array.init (State_sets.length ids) (Hashtbl.find rows);
    accepting = Array.init (State_sets.length ids) (Hashtbl.find finals);
  }

(* Boundary assertions inspect decoded scalar neighbors, never JSON wire bytes.
   Store the previous scalar's wordness and defer assertion closure until the
   next scalar (or end of input) is known. *)
type lookahead = Unknown | Character of bool | End

let determinize_boundaries categories n start finish =
  let word =
    Array.map
      (function
        | Scalars codes -> List.mem (List.hd codes) word_characters
        | Other_scalars _ -> false)
      categories
  in
  let closure previous at_start next seeds =
    let seen = Hashtbl.create 16 in
    let rec visit q =
      if not (Hashtbl.mem seen q) then (
        Hashtbl.add seen q ();
        List.iter
          (function None, target -> visit target | _ -> ())
          (Option.value (Hashtbl.find_opt n.edges q) ~default:[]);
        List.iter
          (fun (boundary, target) ->
            let enabled = match boundary, next with
              | Start_of_input, _ -> at_start
              | End_of_input, End -> true
              | End_of_input, _ -> false
              | (Word_boundary | Non_word_boundary), Unknown -> false
              | (Word_boundary | Non_word_boundary), (Character _ | End) ->
                  let next_word = match next with Character word -> word | _ -> false in
                  (previous <> next_word) = (boundary = Word_boundary)
            in
            if enabled then visit target)
          (Option.value (Hashtbl.find_opt n.assertions q) ~default:[]))
    in
    List.iter visit seeds;
    List.sort Int.compare (Hashtbl.fold (fun q () acc -> q :: acc) seen [])
  in
  let ids = Boundary_states.create 32
  and rows = Hashtbl.create 32
  and finals = Hashtbl.create 32
  and queue = Queue.create () in
  let add previous at_start seeds =
    let states = closure previous at_start Unknown seeds in
    let key = (previous, at_start, states) in
    match Boundary_states.find_opt ids key with
    | Some id -> id
    | None ->
        let id = Boundary_states.length ids in
        Boundary_states.add ids key id;
        Queue.add (id, previous, at_start, states) queue;
        id
  in
  ignore (add false true [ start ]);
  while not (Queue.is_empty queue) do
    let id, previous, at_start, states = Queue.take queue in
    let row =
      Array.mapi
        (fun symbol next ->
          let ready = closure previous at_start (Character next) states in
          let targets =
            List.concat_map
              (fun q ->
                Option.value (Hashtbl.find_opt n.edges q) ~default:[]
                |> List.filter_map (function
                  | Some c, target when c = symbol -> Some target
                  | _ -> None))
              ready
          in
          if targets = [] then -1 else add next false targets)
        word
    in
    Hashtbl.add rows id row;
    Hashtbl.add finals id
      (List.mem finish (closure previous at_start End states))
  done;
  {
    transitions = Array.init (Boundary_states.length ids) (Hashtbl.find rows);
    accepting = Array.init (Boundary_states.length ids) (Hashtbl.find finals);
  }

let constrain_length d lo hi =
  let ids = Hashtbl.create 32
  and rows = Hashtbl.create 32
  and finals = Hashtbl.create 32
  and queue = Queue.create () in
  let add key =
    match Hashtbl.find_opt ids key with
    | Some i -> i
    | None ->
        let i = Hashtbl.length ids in
        Hashtbl.add ids key i;
        Queue.add (i, key) queue;
        i
  in
  ignore (add (0, 0));
  while not (Queue.is_empty queue) do
    let id, (q, length) = Queue.take queue in
    let next =
      Array.map
        (fun target ->
          if
            target < 0
            || match hi with Some bound -> length >= bound | None -> false
          then -1
          else
            add
              ( target,
                match hi with
                | Some _ -> length + 1
                | None -> min lo (length + 1) ))
        d.transitions.(q)
    in
    Hashtbl.add rows id next;
    Hashtbl.add finals id (length >= lo && d.accepting.(q))
  done;
  {
    transitions = Array.init (Hashtbl.length ids) (Hashtbl.find rows);
    accepting = Array.init (Hashtbl.length ids) (Hashtbl.find finals);
  }

let distances d =
  let size = Array.length d.transitions in
  let reverse = Array.make size [] and seen_target = Array.make size (-1) in
  Array.iteri
    (fun q row ->
      Array.iter (fun r ->
        if r >= 0 && seen_target.(r) <> q then (
          seen_target.(r) <- q;
          reverse.(r) <- q :: reverse.(r))) row)
    d.transitions;
  let distance = Array.make size (-1) and queue = Queue.create () in
  Array.iteri
    (fun q yes ->
      if yes then (
        distance.(q) <- 0;
        Queue.add q queue))
    d.accepting;
  while not (Queue.is_empty queue) do
    let q = Queue.take queue in
    List.iter
      (fun r ->
        if distance.(r) < 0 then (
          distance.(r) <- distance.(q) + 1;
          Queue.add r queue))
      reverse.(q)
  done;
  distance

(* A reachable/coaccessible cycle permits arbitrarily long accepted words.
   Otherwise the longest suffix is computed once over the finite DAG. *)
let maximum_bytes dfa =
  let exception Cyclic in
  let live = distances dfa in
  let marks = Array.make (Array.length dfa.transitions) 0 in
  let longest = Array.make (Array.length dfa.transitions) (-1) in
  let pending = Stack.create () in
  Stack.push (0, false) pending;
  try
    while not (Stack.is_empty pending) do
      let state, finishing = Stack.pop pending in
      if live.(state) >= 0 then
        if finishing then (
          let best = ref (if dfa.accepting.(state) then 0 else -1) in
          Array.iter
            (fun next ->
              if next >= 0 && live.(next) >= 0 then
                best := max !best (1 + longest.(next)))
            dfa.transitions.(state);
          longest.(state) <- !best;
          marks.(state) <- 2)
        else if marks.(state) = 1 then raise Cyclic
        else if marks.(state) = 0 then (
          marks.(state) <- 1;
          Stack.push (state, true) pending;
          Array.iter
            (fun next ->
              if next >= 0 && live.(next) >= 0 then
                Stack.push (next, false) pending)
            dfa.transitions.(state))
    done;
    if longest.(0) < 0 then raise Empty;
    Some longest.(0)
  with Cyclic -> None

module Residual_signatures = Hashtbl.Make (struct
  type t = bool * int array
  let equal = ( = )
  (* Inspect the entire row and use the runtime's avalanche mixing. A simple
     multiply/xor fold loses low-bit entropy on repeated transition runs, which
     makes power-of-two hash tables effectively quadratic on Unicode DFAs. *)
  let hash ((_, row) as signature) =
    Hashtbl.hash_param (Array.length row + 2) (Array.length row + 4) signature
end)

(* Finite languages have acyclic live subgraphs. Equal residual languages
   can be hash-consed bottom-up, without general cyclic-DFA partition refinement. *)
let minimize_acyclic dfa =
  let count = Array.length dfa.transitions in
  let live = distances dfa in
  let visited = Array.make count 0 and canonical = Array.make count (-1) in
  let signatures = Residual_signatures.create count and nodes = Hashtbl.create count in
  let pending = Stack.create () in
  Stack.push (0, false) pending;
  while not (Stack.is_empty pending) do
    let state, finishing = Stack.pop pending in
    if finishing then (
      let row =
        Array.map
          (fun next -> if next < 0 then -1 else canonical.(next))
          dfa.transitions.(state)
      in
      (if dfa.accepting.(state) || Array.exists (fun next -> next >= 0) row then
         let signature = (dfa.accepting.(state), row) in
         canonical.(state) <-
           (match Residual_signatures.find_opt signatures signature with
           | Some id -> id
           | None ->
               let id = Hashtbl.length nodes in
               Residual_signatures.add signatures signature id;
               Hashtbl.add nodes id signature;
               id));
      visited.(state) <- 2)
    else if visited.(state) = 1 then
      raise (Invalid "Expected an acyclic automaton")
    else if visited.(state) = 0 then (
      visited.(state) <- 1;
      Stack.push (state, true) pending;
      Array.iter
        (fun next ->
          if next >= 0 && live.(next) >= 0 then Stack.push (next, false) pending)
        dfa.transitions.(state))
  done;
  let root = canonical.(0) in
  if root < 0 then raise Empty;
  let rename state =
    if state = root then 0 else if state = 0 then root else state
  in
  let size = Hashtbl.length nodes in
  let transitions = Array.make size [||]
  and accepting = Array.make size false in
  Hashtbl.iter
    (fun state (final, row) ->
      let target = rename state in
      accepting.(target) <- final;
      transitions.(target) <-
        Array.map (fun next -> if next < 0 then -1 else rename next) row)
    nodes;
  { transitions; accepting }

let wire_dfa ~acyclic categories d =
  let alphabet_size =
    if Array.exists (function
      | Other_scalars _ -> true
      | Scalars codes -> List.exists (fun c -> c >= 128) codes) categories
    then 256 else 128
  in
  let atoms =
    Array.map
      (fun category ->
            let paths = match category with
              | Scalars codes -> Unicode_scalar.included codes
              | Other_scalars excluded -> Unicode_scalar.except excluded in
            let expression =
              Alt
                (List.map
                   (fun path ->
                     Seq
                       (List.map
                          (fun (low, high) -> Chars (range low high))
                          path))
                   paths)
            in
            (* Share the compiled character atom, rather than repeat the
           Unicode range expansion at each decoded-state transition. *)
            let atom = make_nfa () in
            let a, b = build atom expression in
            (minimize_acyclic
                 (determinize ~alphabet:(Array.init alphabet_size Fun.id) atom a (( = ) b))))
      categories
  in
  (* Canonical encodings of scalar values are prefix-free and categories are
     disjoint. Decode one scalar with a shared deterministic prefix machine,
     then advance the decoded DFA. No per-edge Thompson-NFA duplication. *)
  let prefixes = Hashtbl.create 32 and prefix_rows = Hashtbl.create 32
  and terminal = Hashtbl.create 32 and queue = Queue.create () in
  let add_prefix states =
    match Hashtbl.find_opt prefixes states with Some id -> id | None ->
      let id = Hashtbl.length prefixes in
      Hashtbl.add prefixes states id; Queue.add (id, states) queue; id
  in
  ignore (add_prefix (Array.to_list (Array.mapi (fun i _ -> i, 0) atoms)));
  while not (Queue.is_empty queue) do
    let id, states = Queue.take queue in
    let accepted = List.filter_map (fun (category, state) ->
      if atoms.(category).accepting.(state) then Some category else None) states in
    let category = match accepted with [] -> -1 | [c] -> c
      | _ -> raise (Invalid "Overlapping scalar categories") in
    Hashtbl.add terminal id category;
    Hashtbl.add prefix_rows id (Array.init alphabet_size (fun byte ->
      if category >= 0 then -1 else
      let next = List.filter_map (fun (category, state) ->
        let row = atoms.(category).transitions.(state) in
        let target = if byte < Array.length row then row.(byte) else -1 in
        if target < 0 then None else Some (category, target)) states in
      match next with [] -> -1 | _ -> add_prefix next))
  done;
  if acyclic then (
    (* Intern wire residuals while composing a finite decoded DAG. Constructing
       the full product first retains millions of equivalent UTF-8 prefixes. *)
    let signatures = Residual_signatures.create 32 and nodes = Hashtbl.create 32 in
    let intern accepting row =
      if not accepting && Array.for_all (( = ) (-1)) row then -1 else
      let key = accepting, row in
      match Residual_signatures.find_opt signatures key with Some id -> id | None ->
        let id = Hashtbl.length nodes in
        Residual_signatures.add signatures key id; Hashtbl.add nodes id key; id
    in
    let final = intern true (Array.make alphabet_size (-1)) in
    let roots = Array.make (Array.length d.transitions) (-1)
    and visited = Array.make (Array.length d.transitions) false in
    let pending = Stack.create () in
    Stack.push (0, false) pending;
    while not (Stack.is_empty pending) do
      let decoded, finishing = Stack.pop pending in
      if finishing then (
        let memo = Hashtbl.create 16 in
        let rec prefix_state prefix =
          match Hashtbl.find_opt memo prefix with Some id -> id | None ->
            let row = Array.init alphabet_size (fun byte ->
              if prefix = 0 && byte = 34 then
                (if d.accepting.(decoded) then final else -1)
              else let next = (Hashtbl.find prefix_rows prefix).(byte) in
              if next < 0 then -1 else
              let category = Hashtbl.find terminal next in
              if category < 0 then prefix_state next else
              let target = d.transitions.(decoded).(category) in
              if target < 0 then -1 else roots.(target)) in
            let id = intern false row in Hashtbl.add memo prefix id; id
        in
        roots.(decoded) <- prefix_state 0)
      else if not visited.(decoded) then (
        visited.(decoded) <- true;
        Stack.push (decoded, true) pending;
        Array.iter (fun target -> if target >= 0 then Stack.push (target, false) pending)
          d.transitions.(decoded))
    done;
    let row = Array.make alphabet_size (-1) in row.(34) <- roots.(0);
    let root = intern false row in
    if root < 0 then raise Empty;
    let rename state = if state = root then 0 else if state = 0 then root else state in
    let count = Hashtbl.length nodes in
    let transitions = Array.make count [||] and accepting = Array.make count false in
    Hashtbl.iter (fun state (accept, row) ->
      accepting.(rename state) <- accept;
      transitions.(rename state) <- Array.map (fun x -> if x < 0 then -1 else rename x) row) nodes;
    { transitions; accepting })
  else (
  let ids = Hashtbl.create 32 and rows = Hashtbl.create 32
  and finals = Hashtbl.create 32 and queue = Queue.create () in
  let add key = match Hashtbl.find_opt ids key with Some id -> id | None ->
    let id = Hashtbl.length ids in
    Hashtbl.add ids key id; Queue.add (id, key) queue; id
  in
  ignore (add (-1, -1));
  while not (Queue.is_empty queue) do
    let id, (decoded, prefix) = Queue.take queue in
    Hashtbl.add finals id (decoded = -2);
    Hashtbl.add rows id (Array.init alphabet_size (fun byte ->
      if decoded = -1 then (if byte = 34 then add (0, 0) else -1)
      else if decoded = -2 then -1
      else if prefix = 0 && byte = 34 then
        (if d.accepting.(decoded) then add (-2, -2) else -1)
      else
        let next = (Hashtbl.find prefix_rows prefix).(byte) in
        if next < 0 then -1 else
        let category = Hashtbl.find terminal next in
        if category < 0 then add (decoded, next) else
        let target = d.transitions.(decoded).(category) in
        if target < 0 then -1 else add (target, 0)))
  done;
  { transitions = Array.init (Hashtbl.length ids) (Hashtbl.find rows);
    accepting = Array.init (Hashtbl.length ids) (Hashtbl.find finals) })

type compiled = {
  pattern : string;
  min_chars : int;
  max_chars : int option;
  automaton : dfa;
  min_bytes : int;
  max_bytes : int option;
}

let compile pattern lo hi =
  let categories, expression = partition_pattern (parse pattern) in
  let n = make_nfa () in
  let a, b = build n expression in
  let alphabet = Array.init (Array.length categories) Fun.id in
  let decoded =
    if Hashtbl.length n.assertions = 0 then determinize ~alphabet n a (( = ) b)
    else determinize_boundaries categories n a b
  in
  let decoded = constrain_length decoded lo hi in
  let decoded = match hi with None -> decoded | Some _ -> minimize_acyclic decoded in
  let d = wire_dfa ~acyclic:(Option.is_some hi) categories decoded in
  let max_bytes = maximum_bytes d in
  (* The bounded wire construction already interns complete residual rows.
     Re-minimizing it would rebuild the same dense table and reverse graph. *)
  let d = match hi, max_bytes with
    | None, Some _ -> minimize_acyclic d
    | _ -> d
  in
  let distance = distances d in
  if distance.(0) < 0 then raise Empty;
  {
    pattern;
    min_chars = lo;
    max_chars = hi;
    automaton = d;
    min_bytes = distance.(0);
    max_bytes;
  }

let accepts_plan plan value =
  let state = ref 0 in
  String.iter
    (fun c ->
      if !state >= 0 then
        state :=
          if Char.code c >= Array.length plan.automaton.transitions.(!state)
          then -1
          else plan.automaton.transitions.(!state).(Char.code c))
    (Json.canonical_string value);
  !state >= 0 && plan.automaton.accepting.(!state)

let compile_expr expression =
  let n = make_nfa () in
  let start, finish = build n expression in
  if Hashtbl.length n.assertions <> 0 then
    raise (Invalid "Boundary assertions require a decoded scalar alphabet");
  let wide =
    Hashtbl.fold
      (fun _ edges found ->
        List.fold_left
          (fun found (label, _) ->
            match label with
            | None -> found
            | Some byte ->
                if byte < 0 || byte > 255 then
                  raise (Invalid "Wire expression contains a non-byte symbol");
                found || byte >= 128)
          found edges)
      n.edges false
  in
  let alphabet = Array.init (if wide then 256 else 128) Fun.id in
  let automaton = determinize ~alphabet n start (( = ) finish) in
  let distance = distances automaton in
  if distance.(0) < 0 then raise Empty;
  (automaton, distance.(0))

let intersects left right =
  let pending = Queue.create () and seen = Hashtbl.create 32 in
  let visit state =
    if not (Hashtbl.mem seen state) then (
      Hashtbl.add seen state ();
      Queue.add state pending)
  in
  visit (0, 0);
  let found = ref false in
  while (not !found) && not (Queue.is_empty pending) do
    let a, b = Queue.take pending in
    if left.accepting.(a) && right.accepting.(b) then found := true
    else
      let xs = left.transitions.(a) and ys = right.transitions.(b) in
      (* Missing high-byte columns in an ASCII automaton are rejecting edges. *)
      for byte = 0 to min (Array.length xs) (Array.length ys) - 1 do
        if xs.(byte) >= 0 && ys.(byte) >= 0 then visit (xs.(byte), ys.(byte))
      done
  done;
  !found

let of_wire_expression ~pattern ~min_chars ~max_chars expression =
  let automaton, min_bytes = compile_expr expression in
  {
    pattern;
    min_chars;
    max_chars;
    automaton;
    min_bytes;
    max_bytes = maximum_bytes automaton;
  }

(* Reachable product with a finite exclusion trie. Once a wire diverges from
   every excluded prefix, only the original automaton state remains relevant. *)
let exclude_strings plan values =
  let edges = Hashtbl.create 32 and terminals = Hashtbl.create 16 in
  let nodes = ref 1 in
  List.iter
    (fun value ->
      let node = ref 0 in
      String.iter
        (fun byte ->
          let key = (!node, Char.code byte) in
          node :=
            match Hashtbl.find_opt edges key with
            | Some next -> next
            | None ->
                let next = !nodes in
                incr nodes;
                Hashtbl.add edges key next;
                next)
        (Json.canonical_string value);
      Hashtbl.replace terminals !node ())
    values;
  let pending = Queue.create () and states = Hashtbl.create 32 in
  let rows = Hashtbl.create 32 and accepted = Hashtbl.create 32 in
  let visit pair =
    match Hashtbl.find_opt states pair with
    | Some index -> index
    | None ->
        let index = Hashtbl.length states in
        Hashtbl.add states pair index;
        Queue.add (index, pair) pending;
        index
  in
  ignore (visit (0, 0));
  while not (Queue.is_empty pending) do
    let index, (base, node) = Queue.take pending in
    Hashtbl.add accepted index
      (plan.automaton.accepting.(base)
      && (node = -1 || not (Hashtbl.mem terminals node)));
    let row =
      Array.mapi
        (fun byte next ->
          if next < 0 then -1
          else
            let child =
              if node = -1 then -1
              else
                Option.value (Hashtbl.find_opt edges (node, byte)) ~default:(-1)
            in
            visit (next, child))
        plan.automaton.transitions.(base)
    in
    Hashtbl.add rows index row
  done;
  let automaton =
    {
      transitions = Array.init (Hashtbl.length states) (Hashtbl.find rows);
      accepting = Array.init (Hashtbl.length states) (Hashtbl.find accepted);
    }
  in
  let distances = distances automaton in
  if distances.(0) < 0 then raise Empty;
  {
    plan with
    automaton;
    min_bytes = distances.(0);
    max_bytes = maximum_bytes automaton;
  }

(* Product relative to the left language. A dead right state remains reachable
   for subtraction; it is not a reason to discard an otherwise valid wire. *)
let partition plan predicate =
  let pending = Queue.create () and states = Hashtbl.create 32 in
  let rows = Hashtbl.create 32 and matching = Hashtbl.create 32
  and other = Hashtbl.create 32 in
  let visit pair =
    match Hashtbl.find_opt states pair with
    | Some index -> index
    | None ->
        let index = Hashtbl.length states in
        Hashtbl.add states pair index;
        Queue.add (index, pair) pending;
        index
  in
  ignore (visit (0, 0));
  while not (Queue.is_empty pending) do
    let index, (left, right) = Queue.take pending in
    let matches = right >= 0 && predicate.accepting.(right) in
    Hashtbl.add matching index (plan.automaton.accepting.(left) && matches);
    Hashtbl.add other index (plan.automaton.accepting.(left) && not matches);
    let row = Array.mapi (fun byte next ->
        if next < 0 then -1
        else
          let target =
            if right < 0 || byte >= Array.length predicate.transitions.(right)
            then -1 else predicate.transitions.(right).(byte)
          in
          visit (next, target)) plan.automaton.transitions.(left) in
    Hashtbl.add rows index row
  done;
  let transitions = Array.init (Hashtbl.length states) (Hashtbl.find rows) in
  let build accepted =
    let automaton = { transitions;
      accepting = Array.init (Hashtbl.length states) (Hashtbl.find accepted) } in
    let distance = distances automaton in
    if distance.(0) < 0 then None
    else Some { plan with automaton; min_bytes = distance.(0);
                          max_bytes = maximum_bytes automaton }
  in
  (build matching, build other)
