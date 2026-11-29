# End-to-end semantic tasks: first executable CPU set

**Supplemental only:** the main development target is now the [24 original benchmark contract tasks](benchmark_contract_tasks/README.md). These examples are not counted toward that task total.

Updated: 2026-11-25. These tasks exercise the actual OCaml compiler and C++ JSON generator through deterministic prompts and scripted final responses. No learned model was run. Scripted answers test the interface and expected decisions; they do not establish model reasoning accuracy.

[Complete task/schema/script fixtures](../implementation/tasks/semantic_tasks.json) · [Exact prompt/response traces](development_suite/semantic_cpu_trace.json)

## What was implemented

- General string holes with Unicode-scalar min/max length checks and exact compact-JSON byte reservations. String proposals are accepted or rejected atomically; tokenizer masks are not implemented yet.
- Finite choice and required-field conditional dispatch remain compiler-owned. The runtime emits keys and forced constants and retains a completion budget for later fields.
- Typed CPU breakpoints now carry already-committed values. A Python test driver binds task/source/schema metadata into the existing deterministic prompt templates. Expected outputs and scripts are never inserted into the prompt packet.
- Explicit semantic failure events are accepted before committing the hole. The prototype final-frame adapter parses JSON responses and raw newline failure markers; grouped failure slots remain unimplemented.
- The CPU driver replays the answer prefix to reach each next breakpoint. This is a test harness, not the persistent serving engine or a performance measurement.

## Tasks and provenance

| Task | Origin | What must be inferred or extracted |
|---|---|---|
| Calendar extraction | Actual Benchson create-by-description source and reference; explicitly modified schema | Extract title, date, time and venue from a prose announcement |
| Shipping service | Authored scenario | Use deadline and supplied policy to choose service; apply schema consequences |
| Ticket classification | Authored scenario | Distinguish incident from request and identify the affected service from context |

The calendar derivative adds `additionalProperties:false` to the original schema because open-object generation is not implemented yet. It is not counted as success on the unchanged D01 corpus schema. The original schema/hash remain untouched in the 25-case suite. All formats in this slice are annotations, not asserted date/time validators.

## 1. Calendar extraction

**Task:** Extract the event details exactly from the announcement. Do not invent missing values. Return the four required fields.

**Source:**

```text
Dear colleagues,

We are pleased to announce that the **Annual Tech Innovation Conference** will take place on **2026-09-15**. The opening session is scheduled to begin at **09:30:00** in **San Francisco Convention Center, Hall A**. Please mark your calendars and plan to join us for a day of insightful presentations and networking opportunities.
```

**Schema:**

```json
{
  "properties": {
    "event_date": {
      "description": "The date of the event",
      "format": "date",
      "type": "string"
    },
    "event_location": {
      "description": "The location of the event",
      "type": "string"
    },
    "event_time": {
      "description": "The time of the event",
      "format": "time",
      "type": "string"
    },
    "event_title": {
      "description": "The title of the event",
      "type": "string"
    }
  },
  "required": [
    "event_title",
    "event_date",
    "event_time",
    "event_location"
  ],
  "type": "object",
  "additionalProperties": false
}
```

**Expected output:**

```json
{
  "event_title": "Annual Tech Innovation Conference",
  "event_date": "2026-09-15",
  "event_time": "09:30:00",
  "event_location": "San Francisco Convention Center, Hall A"
}
```

## 2. Deadline-based shipping selection

**Task:** Choose the shipping method that meets the requested deadline; copy the destination exactly. Set note to the requested handling instruction. Omit any optional field not needed.

**Source:**

```text
{
  "request": "Send the glass vase to 18 River Rd, Boston. It must arrive tomorrow. Handling instruction: Keep upright.",
  "policy": "Ground takes 3\u20135 days. Air arrives tomorrow. Air shipments require insulated packaging."
}
```

**Schema:**

```json
{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "address": {
      "type": "string",
      "minLength": 1
    },
    "method": {
      "enum": [
        "ground",
        "air"
      ],
      "description": "Choose the service that meets the deadline using the supplied service policy."
    },
    "insulated": {
      "const": true
    },
    "note": {
      "type": "string",
      "maxLength": 120
    }
  },
  "required": [
    "method",
    "note"
  ],
  "if": {
    "properties": {
      "method": {
        "const": "air"
      }
    }
  },
  "then": {
    "required": [
      "address",
      "insulated"
    ]
  }
}
```

**Expected output:**

```json
{
  "method": "air",
  "address": "18 River Rd, Boston",
  "insulated": true,
  "note": "Keep upright."
}
```

## 3. Support incident classification

**Task:** Classify the report using the policy, identify the affected service, and explain the decision. Copy the supplied short summary exactly.

**Source:**

```text
Report: Customers can search products and sign in, but every checkout payment fails. Short summary: Checkout payments are failing. Policy: An interruption of existing functionality is an incident; a desired new capability is a request.
```

**Schema:**

```json
{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "summary": {
      "type": "string",
      "minLength": 1,
      "maxLength": 100
    },
    "category": {
      "enum": [
        "request",
        "incident"
      ]
    },
    "service": {
      "enum": [
        "payments",
        "search",
        "accounts"
      ]
    },
    "reason": {
      "type": "string",
      "minLength": 1,
      "maxLength": 140
    }
  },
  "required": [
    "summary",
    "category",
    "reason"
  ],
  "if": {
    "properties": {
      "category": {
        "const": "incident"
      }
    }
  },
  "then": {
    "required": [
      "service"
    ]
  }
}
```

**Expected output:**

```json
{
  "category": "incident",
  "summary": "Checkout payments are failing.",
  "service": "payments",
  "reason": "Existing payment functionality is interrupted."
}
```

## Separating cases and failure expectations

| Case | Expected outcome |
|---|---|
| Shipping explicitly requests ground | Choose ground; task-authorized omission of optional address/insulation; no forced air behavior |
| Calendar venue not supplied | `EVIDENCE_MISSING` after earlier fields; no partial successful document |
| Drone explicitly requested, substitutions forbidden | `SOURCE_SCHEMA_CONFLICT`, not a coerced air/ground answer |
| Calendar document byte cap is five | `NO_INSTANCE_WITHIN_LIMITS` at compilation, no filler calls |
| Exact event title exceeds deployment capacity | `ANSWER_OUTSIDE_LIMITS`; do not shorten the requested title |
| Ticket answer says search instead of payments | JSON remains schema-valid; semantic reference check fails |

These are nine scenarios: four expected correct completions, four explicit failures, and one intentionally wrong but schema-valid completion. Every scripted scenario has the expected observed outcome; this is not a nine-out-of-nine model-quality score. Failure recognition is scripted here and will be evaluated for false abstention and missed conflicts when the model is connected.

## Reproduce

```sh
.venv-structured-gen/bin/python -m implementation.run_semantic_tasks --output docs/development_suite/semantic_cpu_trace.json
.venv-structured-gen/bin/python -m unittest discover -s implementation/tests -v
```

## Next integration boundary

Implement the persistent generator API and tokenizer-aware masks, then connect a real model to these same task packets. Preserve task/source/scoring while comparing prompt interfaces and masks. The original 25-schema development set remains the broader acceptance target; these narrower derivatives are explicitly supplementary. No GPU session has been provisioned.
