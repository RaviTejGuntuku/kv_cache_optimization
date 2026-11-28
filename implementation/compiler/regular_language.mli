exception Unsupported of string
(** Exact anchored regular-language adapter. Unsupported syntax is explicit. *)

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

type compiled = private {
  pattern : string;
  min_chars : int;
  max_chars : int option;
  automaton : dfa;
  min_bytes : int;
  max_bytes : int option;
}

val maximum_bytes : dfa -> int option
(** Exact longest accepted wire; None when the language is unbounded. *)

val compile : string -> int -> int option -> compiled
val accepts_plan : compiled -> string -> bool

(* Compile a byte wire language without adding JSON string quoting. *)
val compile_expr : expr -> dfa * int

val minimize_acyclic : dfa -> dfa
(** Exact bottom-up minimization of a finite-language automaton. *)

val intersects : dfa -> dfa -> bool
(** Exact nonempty intersection, by reachable product states. Supports cyclic
    languages and both byte alphabet widths; does not enumerate accepted words. *)

val of_wire_expression :
  pattern:string -> min_chars:int -> max_chars:int option -> expr -> compiled
(** Build a string domain from a canonical JSON string wire expression. *)

val exclude_strings : compiled -> string list -> compiled
(** Exact finite subtraction of decoded strings, performed entirely AOT. *)

val partition : compiled -> dfa -> compiled option * compiled option
(** Exact intersection and difference, by reachable product states. Both
    languages retain the left plan's canonical wire convention. *)
