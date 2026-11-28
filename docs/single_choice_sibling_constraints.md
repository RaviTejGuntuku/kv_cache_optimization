# Single-choice sibling constraints and tag proofs

A single anyOf/oneOf with ordinary sibling assertions now uses the same exact linear distribution as an explicit conjunction of one choice and deterministic common constraints. Each branch receives the common constraints; no branch overwrites them. Independent property schemas remain independent. Interacting choice products still reject at the existing composition boundary.

Presence-only choices retain their specialized exact field-set constructor. An initial generic-distribution experiment displaced that constructor and failed focused regressions; it was not promoted. Its diagnostic run is retained as `pilot_20261126_headroom44_sibling_intersections`. The corrected experiment is separately identified with the `_fixed` suffix.

Closed-object disjointness recognizes both absent keys and explicitly false property schemas. Such false properties can be introduced by exact intersection with a closed branch. Required tag fields whose string patterns are disjoint can also be certified by DFA intersection emptiness. This uses existing supported regex syntax, preserves all values in each branch, and introduces no runtime solver. Optional tags, non-string tags, and overlapping patterns are not treated as proofs.

Focused tests cover sibling assertions, closed scope, valid alternatives, invalid overlaps, duplicate presence branches and unchanged rejection of choice products. Saved original-corpus probes are scripted reachability tests, not model-inference results. Full source schemas remain unchanged.
