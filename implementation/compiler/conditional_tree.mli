(** Consequence trees whose guards inspect the same already-chosen controller.
    Preparing checks every arm; selecting follows one path without enumerating
    combinations of independent controllers. *)
type t

val prepare :
  controller:string -> path:string -> check_predicate:(Schema.t -> unit) ->
  leaf:(Schema.t option -> Schema.t option) -> Schema.t option -> t

val select :
  path:string -> matches:(Schema.t -> Json.t -> bool) -> Json.t option -> t ->
  Schema.t option
