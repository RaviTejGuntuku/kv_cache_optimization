# Model–generator contract review

User direction, November 29, 2026: deterministic generation supplies schema
structure; the learned model makes explicit semantic choices where tractable.
Masks are local enforcement mechanisms, not the primary whole-schema executor.
New GPU cohorts are held for this discussion. The original60 stream experiment
is retained as an exploratory interface ablation, not the settled architecture.

## Evidence motivating the review

- Whole-document streaming made property-name selection an implicit branch choice.
  M284 excluded tanker when vessel_type was emitted before its required certificate;
  M276 similarly selected pasteurized rather than raw through field order.
- Compact-only formatting blocked preferred whitespace-bearing string tokens.
- Injecting partial string lexemes changed token boundaries before semantic copying.
- Optional omissions and early list endings also occurred with unblocked argmax;
  the mask defects do not explain every semantic error.
- Broad vocabulary masks cost 295.66 seconds of one 300-second request, versus
  5.63 seconds of GPU decode. This is evidence against treating that prototype as
  the optimized reusable-artifact implementation.

## Intended ownership

| Work | Owner | Local mask purpose |
|---|---|---|
| Select a category/enum | Model, explicit options with stable meanings | Valid answer index and completion |
| Decide whether source supports an optional field | Model, source-grounded question | Valid include/omit/failure response |
| Supply keys, punctuation, constants | Deterministic generator | No model sampling needed |
| Apply consequences of selected controllers | Compiled plan/runtime | No model branch inference through key order |
| Fill strings/numbers | Model | Necessary local schema/value and completion constraints |
| Fill a simple coherent list | Candidate model hole grouping | List/value constraints; scope remains to be agreed |

Example M284: ask which vessel category is supported by the source, with explicit
cargo/sail/tanker/research options. The runtime maps the selected option to tanker,
then activates the certificate requirement. It never asks the model to discover
that choosing a particular property name commits to tanker or excludes it.

Context should retain source material and prior resolved answers. Stable option IDs
and acknowledgements of resolved values avoid the old index-renumbering ambiguity.
Descriptions augment reusable question stems. No reference answer enters generation.
The schema may be supplied as context; instructions must clearly distinguish that
context from the current answer contract. Prefix context and explicit questions can
be compared without turning the whole document into one masked generation task.

## Matters to settle before further architecture-dependent runs

1. Hole size: individual values versus whole simple lists or coherent records.
2. Presentation: explicit questions for decisions, with JSON-prefix context for
   value filling, versus a uniform question interface.
3. Minimal masking: finite-choice response syntax; local value constraints needed
   for conformance; separate unrestricted-output diagnostic mode with explicit
   validation/failure. Removing masks cannot itself guarantee valid answers.
4. Missing evidence: retain explicit failure handling instead of forcing a guessed
   category/value merely because the schema requires an answer.

This is a design-review brief, not approval of a new implementation. No new scope
rejection or alternative-pruning rule follows from it. Existing compiler support
remains six additions with M-eval-287 and T20 intentionally rejected. Controller-
first correction and exact local lexical fixes remain tested, reusable work.
