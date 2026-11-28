# Serial model–generator walkthroughs

Synthetic design examples, not benchmark samples or observed model runs. Every
schema and listed satisfying/violating instance is checked in
[the JSON fixtures](serial_runtime_examples.json). The end-to-end behavior below
specifies the proposed implementation; the compiler/runtime is not yet implemented.

Each model call includes a trusted protocol instruction: answer exactly in the
specified codec, use only task-authorized evidence/inference, and report missing,
ambiguous or incompatible evidence through the §23 failure frame. Reasoning is a
backend experiment setting; only the final segment below reaches the generator.
`[EOS]` denotes the native completion event, not text the model must spell.

## A. Shipping: the first property cannot be decided first

**Original user task:** Create the shipping instruction. Use exactly the requested
method, full address and listed labels; do not add labels.

**Source:** Deliver the glass vase to 18 River Rd, Boston. Add FRAGILE and KEEP_DRY labels.

**Schema, preserving source property order:**

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "address": {
      "type": "string",
      "minLength": 1,
      "maxLength": 120,
      "description": "Full street delivery address supplied in the request."
    },
    "method": {
      "enum": [
        "pickup",
        "delivery"
      ]
    },
    "labels": {
      "type": "array",
      "items": {
        "enum": [
          "FRAGILE",
          "KEEP_DRY",
          "RUSH"
        ]
      },
      "minItems": 1,
      "maxItems": 3,
      "uniqueItems": true,
      "contains": {
        "const": "FRAGILE"
      }
    }
  },
  "required": [
    "method",
    "labels"
  ],
  "additionalProperties": false,
  "if": {
    "properties": {
      "method": {
        "const": "delivery"
      }
    },
    "required": [
      "method"
    ]
  },
  "then": {
    "required": [
      "address"
    ]
  },
  "else": {
    "not": {
      "required": [
        "address"
      ]
    }
  }
}
```

**AOT plan:** address appears first, but its presence depends on method. Compile
pickup → address absent, delivery → address required. Both methods have feasible
schema continuations. Labels have three explicit semantic values, no duplicates,
and must contain FRAGILE. No runtime feasibility search is required.

**Call A1 — choose the controller first:**

```text
Decision: /method
Task/context: Create the shipping instruction. Use exactly the requested method,
full address and listed labels; do not add labels.
Source: Deliver the glass vase to 18 River Rd, Boston.
Add FRAGILE and KEEP_DRY labels.
Already decided: none
Question: Select one listed option for "/method" that satisfies the task.
0: pickup — address must be absent
1: delivery — full address is required
Answer: one option index, or the failure frame from the protocol.
```

Illustrative final answer: `1 [EOS]`. The generator commits `method = "delivery"`,
activates the address requirement and returns to the deferred first property.
The source does not authorize changing to pickup merely to avoid providing an address.

**Call A2 — fill the address:**

```text
Decision: /address
Task/context: Create the shipping instruction. Use exactly the requested method,
full address and listed labels; do not add labels.
Source: Deliver the glass vase to 18 River Rd, Boston.
Add FRAGILE and KEEP_DRY labels.
Already decided: method = delivery
Question: Provide a value for "/address" that satisfies the task.
Constraints: nonempty string; at most 120 characters.
Answer: one JSON string, or the failure frame from the protocol.
```

Illustrative final answer: `"18 River Rd, Boston" [EOS]`.

**Call A3 — fill the entire simple list:**

```text
Decision: /labels
Task/context: Create the shipping instruction. Use exactly the requested method,
full address and listed labels; do not add labels.
Source: Deliver the glass vase to 18 River Rd, Boston.
Add FRAGILE and KEEP_DRY labels.
Already decided: method = delivery; address = 18 River Rd, Boston
Question: Provide the complete list for "/labels" that satisfies the task.
0: FRAGILE
1: KEEP_DRY
2: RUSH
Constraints: 1–3 indices; no repeats; include index 0.
Answer: one JSON list of indices, or the failure frame from the protocol.
```

Illustrative final answer: `[0,1] [EOS]`. Local constrained decoding can enforce the
index set, count, uniqueness and required match. The unrestricted arm receives the
same request; `[0,0]` is a failed response, not repaired into `[0,1]`.

**Generator output, serialized in schema property order:**

```json
{"address":"18 River Rd, Boston","method":"delivery","labels":["FRAGILE","KEEP_DRY"]}
```

Decision order was method → address → labels. Serialization order is address →
method → labels. Neither changes the schema's validity rules. The generator emits
field names, quotes, separators and mapped enum values; it does not ask the model
to regenerate the whole object.

**Missing-evidence variant:** the source instead says “Deliver the glass vase to the
customer in Boston,” with no street address. A1 can still select delivery. At A2,
the intended response is `\n!FAIL EVIDENCE_MISSING [EOS]` (escaped framing shown).
The request fails at `/address`; no shipping document is returned. Boston alone
must not be promoted to a full street address, and pickup is not a permitted
semantic workaround despite being schema-valid in other requests.

## B. Rich invoice list: group values, keep structure deterministic

**Original user task:** Extract the invoice lines in their source order. Copy unit
prices exactly; do not infer missing prices.

**Source:** Invoice INV-17. Line 1: SKU A, quantity 2, unit price 12.50.
Line 2: SKU B, quantity 1, unit price 8.00.

**Schema:**

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "invoice_id": {
      "const": "INV-17"
    },
    "lines": {
      "type": "array",
      "minItems": 2,
      "maxItems": 2,
      "items": {
        "type": "object",
        "properties": {
          "quantity": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100
          },
          "sku": {
            "enum": [
              "A",
              "B"
            ]
          },
          "unit_price": {
            "type": "number",
            "minimum": 0,
            "multipleOf": 0.01
          }
        },
        "required": [
          "quantity",
          "sku",
          "unit_price"
        ],
        "additionalProperties": false
      }
    }
  },
  "required": [
    "invoice_id",
    "lines"
  ],
  "additionalProperties": false
}
```

The generator owns the root object and two line-object outlines. Unlike A's flat
label list, this is a record list. The initial grouped-hole plan asks once per
record for its related semantic values, without asking the model to supply keys.
This grouping is an experimental choice, not a requirement to make n calls for
all arrays or a claim that whole-record-list generation is impossible.

**Call B0 — verify a source-bound fixed fact:**

```text
Decision: /invoice_id (CHECK_EVIDENCE)
Task/context: Extract invoice lines in source order; copy stated values exactly.
Source: Invoice INV-17. Line 1: SKU A, quantity 2, unit price 12.50.
Line 2: SKU B, quantity 1, unit price 8.00.
Already decided: none
Question: Check whether the listed fixed values are compatible with the task and source.
Fixed values: {"/invoice_id":"INV-17"}
0: compatible
Answer: index 0, or the failure frame from the protocol.
```

Illustrative answer: `0 [EOS]`. The generator emits INV-17 as the schema requires.
If the source instead explicitly identified INV-18, the appropriate response is
`SOURCE_SCHEMA_CONFLICT`, not deterministic emission of a false invoice ID. A
trusted structured invoice-ID input could replace this model check with a direct
comparison; do not assume such structured evidence exists for arbitrary text.

**Call B1 — first line:**

```text
Decision: /lines/0
Task/context: Extract the invoice lines in their source order. Copy unit prices
exactly; do not infer missing prices.
Source: Invoice INV-17. Line 1: SKU A, quantity 2, unit price 12.50.
Line 2: SKU B, quantity 1, unit price 8.00.
Already decided: invoice_id = INV-17; two line positions are required.
Question: Provide values for ["/lines/0/quantity","/lines/0/sku","/lines/0/unit_price"] in the listed order to satisfy the task.
SKU options: 0 = A; 1 = B.
Constraints: integer quantity 1–100; nonnegative price in multiples of 0.01.
Answer: [quantity, sku_index, unit_price].
Failure slots: 0 = quantity; 1 = sku; 2 = unit_price.
```

Illustrative answer: `[2,0,12.50] [EOS]`. The runtime checks and commits the entire
tuple, then serializes `{ "quantity":2, "sku":"A", "unit_price":12.50 }` internally.
It performs no floating-point rounding to rescue a price such as 12.505.

**Call B2 — second line:**

```text
Decision: /lines/1
Task/context: Extract the invoice lines in their source order. Copy unit prices
exactly; do not infer missing prices.
Source: Invoice INV-17. Line 1: SKU A, quantity 2, unit price 12.50.
Line 2: SKU B, quantity 1, unit price 8.00.
Already decided: invoice_id = INV-17;
lines[0] = {quantity: 2, sku: A, unit_price: 12.50}.
Question: Provide values for ["/lines/1/quantity","/lines/1/sku","/lines/1/unit_price"] in the listed order to satisfy the task.
SKU options: 0 = A; 1 = B.
Constraints: integer quantity 1–100; nonnegative price in multiples of 0.01.
Answer: [quantity, sku_index, unit_price].
Failure slots: 0 = quantity; 1 = sku; 2 = unit_price.
```

Illustrative answer: `[1,1,8.00] [EOS]`.

**Completed output:**

```json
{"invoice_id":"INV-17","lines":[{"quantity":2,"sku":"A","unit_price":12.50},{"quantity":1,"sku":"B","unit_price":8.00}]}
```

**Late failure variant:** source line 2 omits its price. B2 reports
`\n!FAIL EVIDENCE_MISSING 2 [EOS]`. Slot 2 maps to `/lines/1/unit_price`.
Even though line 1 is internally committed, the request returns only an error;
there is no partial invoice, zero-price insertion, guessed price or retry.

If the model realizes the problem after drafting `[1,1,`, the abort route is still
available: `[1,1,\n!FAIL EVIDENCE_MISSING 2 [EOS]`. Discard that draft entirely.
This is why an error outcome must remain possible inside a constrained hole.

## C. Source/schema conflict: a valid answer can still be wrong

**Original user task:** Extract the currency stated in the source; do not convert
or substitute currencies.

**Source:** Invoice currency: EUR.

**Schema:**

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "currency": {
      "enum": [
        "USD",
        "GBP"
      ]
    }
  },
  "required": [
    "currency"
  ],
  "additionalProperties": false
}
```

The schema compiles: USD and GBP are both valid schema witnesses. Neither is a
correct answer for this source and task.

```text
Decision: /currency
Task/context: Extract the stated currency; do not convert or substitute currencies.
Source: Invoice currency: EUR.
Already decided: none
Question: Select one listed option for "/currency" that satisfies the task.
0: USD
1: GBP
Answer: one option index, or a protocol failure.
If the source requires an excluded value, report SOURCE_SCHEMA_CONFLICT.
```

Intended answer: `\n!FAIL SOURCE_SCHEMA_CONFLICT [EOS]`. No output object is
returned. A mask that allows only 0 or 1 would conceal the incompatibility and force
a schema-valid but factually wrong answer. The failure route fixes that protocol
problem; it does not prove the model always notices the incompatibility.

Contrast the error classes:

| Source | Appropriate semantic outcome |
|---|---|
| No currency appears | EVIDENCE_MISSING |
| Both USD and GBP appear with no way to identify invoice currency | EVIDENCE_AMBIGUOUS |
| EUR explicitly appears and conversion is forbidden | SOURCE_SCHEMA_CONFLICT |
| USD explicitly appears | Success index 0 |

## D. Keyword order is not “last rule wins”

**Original user task:** Return an integer satisfying the supplied schema.

**Schema:**

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "integer",
  "allOf": [
    {
      "minimum": 10
    },
    {
      "maximum": 5
    }
  ]
}
```

No model call occurs. The deterministic numeric intersection proves the domain
empty: an integer cannot be both at least 10 and at most 5. Return
`UNSATISFIABLE_SCHEMA` at compile time. Reversing the two `allOf` branches changes
nothing. This is a schema contradiction, unlike C's source/schema conflict.

A source-order interpreter that treats the later bound as replacing the earlier
one would incorrectly accept 5 or 10. Our scheduling order determines which ready
question is asked first, not which assertions survive.

## E. Semantic order not expressed by the schema

Consider source order `recommendation`, then `summary`, both ordinary strings.
If the task says “the recommendation must quote the first sentence of the summary,”
the schema alone does not encode that prerequisite. An application can explicitly
supply summary → recommendation as task metadata, or request a joint semantic group.
Without that metadata, we cannot claim the compiler automatically discovered the
relationship from the JSON Schema. Full task context remains available to the model.

This is distinct from A: method → address is a structural dependency that the
compiler can derive from the conditional. In either case execution stays serial.

## What these examples establish—and do not

They establish precise proposed interfaces, dependency-order behavior and expected
error handling. The schema checks verify example validity and the simple numeric
contradiction. They do not prove factual answerability, correct model abstention,
implemented compiler support, latency or semantic quality. Those require runtime
and model experiments with both constrained and unrestricted response arms.
