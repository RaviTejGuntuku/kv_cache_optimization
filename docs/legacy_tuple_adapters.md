# Legacy positional-array adapters

Drafts 4, 6, 7 and the supported static fragment of 2019-09 now translate array-valued `items` into the typed positional-array constructor. Each original prefix schema constrains its own position; `additionalItems` constrains only the tail. Missing `additionalItems` permits the tail. With homogeneous `items`, `additionalItems` does not close the array.

Resolution happens against original source locations, including references inside prefix/tail schemas and pointers into a tuple. Recursive decoding maps translated `prefixItems`/`items` locations back to source `items`/`additionalItems` locations. Deepest-first mapping handles nested tuples without rewriting ordinary property names. Modern reference siblings remain assertions in 2019-09; legacy reference siblings keep their original behavior.

The runtime uses the existing bounded positional and recursive procedures. No retry, new runtime solver or artifact opcode is introduced. The existing restriction on positional uniqueness/matching combinations remains. Dynamic references and branch-dependent unevaluated-item tracking remain outside scope.

Focused validation: 35 legacy tests passed against original-dialect validators. Six tuple test methods then passed with additional nested recursive-location checks. Cases include short prefixes, closed/typed/open tails, invalid positions, static references, recursive prefix/tail values and 2019-09 reference siblings. The primary compiler then passed the full 462-test regression (354.2 seconds).
