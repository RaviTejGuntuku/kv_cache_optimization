(** Exact Boolean specialization over one finite scalar and one presence bit. *)
type disposition = Impossible | Forbidden | Optional | Required
type partition = { controller : string; member : string;
                   cells : (Json.t option * disposition) list }
val partition : Schema.assertions -> partition option
