# Targeted 60 semantic error audit — 2026-11-29

Scope: Qwen3-8B, reasoning off, frozen experiment implementation b335f04f.
Representative records are repetition 3, resident artifact. Findings do not change
raw measurements or authorize claims that untested fixes improve measured results.

## Confirmed implementation causes

1. Numeric masks reject equivalent trailing-zero spellings. M-eval-286 source says
   1.050, equivalent to reference 1.05. The model emits 1.050, cannot stop, and
   eventually emits 1.050000000000001. CPU compiler probe accepts 1.05 but does not
   accept 1.050 or 1.0500 as complete answers. The coefficient rule in
   implementation/compiler/numeric_profile_language.ml:92 forbids a final zero.
   Saved masks remove approximately all mass immediately after 1.050; blocked-token
   identities were not recorded, so the identity of the desired token is unknown.
   Fix candidate: accept equivalent numeric spellings, not post-hoc rounding.
   Five tasks have only tiny numeric discrepancies: T10, M-eval-267, M-eval-286,
   M-eval-434, M-eval-418. Three others combine these with substantive failures.
2. B-o60293 cipher list is cut at exactly 256 JSON wire bytes. Saved completion
   control forces closing quote and EOS. completion_certificate.py defaults
   max_value_bytes to 256; the experiment does not override it. This is a capacity
   limitation of our execution policy, not a source-data ambiguity. Configure
   capacity from extraction needs and disclose limits; no schema-validity check
   can recover the source facts omitted by forced early closure.

## Confirmed model decisions; interface changes to test

- 16/27 failed tasks have missing reference facts. M-eval-052 explicitly supplies
  density 320.0 and ion concentration 142.3. The model answers omit to both generic
  presence prompts, with negligible mask mass removed and no argmax blocked.
  XGrammar and plain decoding include them. Ask whether the source supplies the
  field, not simply whether it should be included.
- M-eval-262 contains seven trails and three mitigation actions. The model chooses
  seven actions with negligible mask interference; the runtime requires seven
  item answers, producing three correct actions plus four empty strings. Improve
  source-count prompts or evaluate generating simple lists as a single hole.
- M-eval-176 returns the property name loft_cohort instead of Brighton-Valley-2026.
  This is a real extraction failure; a conflicting whole-document instruction in
  the source prompt is a plausible contributor, not a proven cause.
- M-eval-219 finite options differ in ordering from the schema enum and are
  renumbered as uniqueness removes choices. Saved history contains raw indices,
  not resolved-value acknowledgements. Stable IDs and explicit resolved values
  are candidates; a causal ablation remains necessary.

Prompt implementation: sequential_prompt.py retains original whole-document
instructions and repeats the schema, while its wrapper says answer one question.
Generic stems are at lines 129–133. sequential_holes.py:298 stores index replies.
Whole-document baselines avoid the extra presence/count/index decisions. More
calls and decisions can lose semantic fidelity even while enforcing schema rules.

## Dataset / scorer issue

T11 asks for reasonable integer class breakpoints and uses coupe ID 042581. Our
reference comparison assumes exact [10,20,30,40,50,60] and CPE-042581. The source
does not justify those exact requirements. Baseline alternatives can be valid.
Our shorter breakpoint range still needs review. Do not blanket-pass T11; replace
this exact-reference oracle with a task-specific source-grounded rubric applied
to all systems. No T11 score changed in this audit.

## Human adjudication

manual_review.json records the user's 13 decisions with output hashes. Ours' three
review cases pass; nine XGrammar cases pass and B-kb_97_Normalized fails. Only
identical saved outputs inherit these decisions. Original automatic scores remain
unchanged; derived website artifacts contain both. Other systems have not received
this same human review, so review coverage is asymmetric.

## Cache / serving facts

This experiment uses a direct Transformers BF16/SDPA loop. Session.prefix reuses
GPU-resident past_key_values across hole requests, cropping to the common token
prefix and prefilling only the suffix. Each document starts fresh KV. Compiled
artifact reuse is independent of this KV reuse. No vLLM/SGLang server, cross-document
prefix cache, CPU/disk KV offload or KV-prefetch subsystem is used. The experiment
therefore does not measure an optimized production serving stack.

## Next validation, before claiming improvement

CPU tests for numeric equivalent spellings and string-capacity boundaries first;
then a frozen small GPU diagnostic cohort comparing old/new presence/count/value
interfaces. Keep all previous measurements. Log blocked top-token identities as
well as removed mass to distinguish model intent from mask-induced continuation.

## Follow-up: schema-independent semantic audit

The user authorized source-answer judgments for llguidance and unconstrained and
clarified that semantics must not depend on schema conformance. The saved manifest
now records these assistant judgments, reasoning, exact output hashes and superseded
prior decisions. This is not a blinded independent evaluator.

- XGrammar M-eval-290/287: semantic pass, schema fail. The correct values appear
  under keys with trailing spaces. Do not conflate interface correctness with facts.
- Unconstrained M-eval-219: semantic pass despite notes_ref=C12 violating minLength.
- Unconstrained B-sp_266: all session facts correct; extra self metadata copies
  supplied schema metadata. Semantic pass, schema fail.
- Unconstrained B-kb_1028: semantic fail independently of duplicate keys: it invents
  a nonempty fieldsV1 tree although the source specifies an empty fields set.
- T15: XGrammar, llguidance, plain outputs are identical and invent weathering and
  absence of associated elements. All fail. Previous XGrammar user pass retained
  as superseded, not silently discarded.
- M-eval-304: XGrammar/plain infer offset zero from no recorded offset; both fail.
  This supersedes the earlier XGrammar blanket review pass.
- T11: XGrammar/llguidance/plain have reasonable 10..60 class sequences; all pass.
  Ours stops at35 while the reported range ends60; its failure remains.
- M-eval-462: generic required property has no prescribed semantic interpretation;
  source-supported string accepted consistently with user's earlier decision.

Updated representative counts (pass / fail / unscored final answer): ours25/27/8,
XGrammar43/13/4, llguidance22/9/29, unconstrained47/13/0. Raw automatic scores and
schema-conformance results are unchanged. All previously unresolved completed
answers have adjudication; this is not an exhaustive blind audit of every pass.

Beyond numeric errors, the main supported explanation is that hole generation adds
semantic decisions (presence, count, option-index interpretation) that whole-document
generation does not require. Source facts are in the prompt, but generic questions
and hard commitment to early answers can lose them. The model is the same; this is
an interface/execution problem to investigate, not evidence of weaker model weights.
Evidence for omissions and count errors is direct. Instruction conflict and unstable
option numbering remain hypotheses requiring controlled prompt ablations.
