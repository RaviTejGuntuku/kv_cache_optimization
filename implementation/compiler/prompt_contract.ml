(* Model-facing policy is separate from the executable schema domain. The
   compiler owns reusable decision stems; evidence and sampled values enter only
   at execution time. No prompt text changes validation or native plan meaning. *)
type breakpoint =
  | Choice
  | Presence
  | Value
  | List_value
  | Count
  | Group
  | Check_evidence

type codec =
  | Index
  | Presence_index
  | Json_value
  | Json_list
  | Item_count
  | Tuple
  | Confirmation

type template = { breakpoint : breakpoint; question : string; codec : codec }
type t = { templates : template list }

let template breakpoint question codec = { breakpoint; question; codec }

let current =
  {
    templates =
      [
        template Choice
          "Select one listed option for {target} that satisfies the task." Index;
        template Presence
          "Decide whether to include {target} to satisfy the task."
          Presence_index;
        template Value "Provide a value for {target} that satisfies the task."
          Json_value;
        template List_value
          "Provide the complete list for {target} that satisfies the task."
          Json_list;
        template Count
          "Choose the number of items for {target} needed to satisfy the task."
          Item_count;
        template Group
          "Provide values for {targets} in the listed order to satisfy the \
           task."
          Tuple;
        template Check_evidence
          "Check whether the listed fixed values are compatible with the task \
           and source."
          Confirmation;
      ];
  }

let breakpoint_name = function
  | Choice -> "CHOICE"
  | Presence -> "PRESENCE"
  | Value -> "VALUE"
  | List_value -> "LIST"
  | Count -> "COUNT"
  | Group -> "GROUP"
  | Check_evidence -> "CHECK_EVIDENCE"

let codec_name = function
  | Index -> "index"
  | Presence_index -> "presence_index"
  | Json_value -> "json_value"
  | Json_list -> "json_list"
  | Item_count -> "count"
  | Tuple -> "tuple"
  | Confirmation -> "confirmation"

let sequential : Json.t =
  `Assoc
    [ ("version", `String "sequential-holes-v1");
      ("turn_policy", `String "append-only");
      ("initial_reasoning", `Bool false);
      ("reference_schema", `String "once");
      ("mask_modes", `List [ `Int 0; `Int 1; `Int 2 ]);
      ("default_mask_mode", `Int 2);
      ("validation", `String "all-modes-before-commit");
      ("retries", `Int 0) ]

let to_json contract : Json.t =
  let templates =
    List.map
      (fun { breakpoint; question; codec } ->
        ( breakpoint_name breakpoint,
          `Assoc
            [
              ("question", `String question);
              ("response_codec", `String (codec_name codec));
            ] ))
      contract.templates
  in
  `Assoc
    [
      ("version", `String "compiler-hole-contract-v1");
      ("renderer", `String "concise-hole-v1");
      ("templates", `Assoc templates);
      ( "context_policy",
        `Assoc
          [
            ("schema_options", `String "semantic-summary");
            ("schema_summary_depth", `Int 1);
            ("committed_values", `String "deduplicate-exact-ancestors");
            ("task_and_source", `String "preserve-evidence");
            ("reasoning", `String "explicit-caller-policy");
            ("failure_frames", `String "backend-capability");
          ] );
      ("enforcement", `String "native-plan");
    ]
