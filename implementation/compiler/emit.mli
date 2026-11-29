val plan : Plan.t -> Json.t
(** Serialize a checked generation plan to the runtime wire format. *)

type program = { entry : Json.t; procedures : Json.t list }

val program : Plan.t -> program
(** Serialize shared procedure bodies once in dependency order. *)
