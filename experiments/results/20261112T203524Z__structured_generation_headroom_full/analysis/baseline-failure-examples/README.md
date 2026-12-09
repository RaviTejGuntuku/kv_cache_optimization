# November headroom baseline failure examples

Source: November 12, 2026 MI355X full study, archived as **44 schemas × 4 models × 3 methods = 528 attempts**. This is the completed November three-baseline cohort; the archive calls it 44 rather than 40. These historical runs used reasoning and a 4,096-token final budget, unlike the December SchemaMason experiment.

“Non-termination” below means failure to finish within the recorded budget, not proof that a decoder would run forever. Completed schema violations, invalid JSON, compiler rejections, and incomplete generations are distinct outcomes.

| Method | Recorded statuses (176 assigned each) |
|---|---|
| xgrammar | incomplete: 23, reasoning_incomplete: 5, schema_error: 10, valid: 138 |
| llguidance | incomplete: 15, reasoning_incomplete: 4, unsupported_schema: 48, valid: 109 |
| unconstrained | incomplete: 1, json_error: 8, reasoning_incomplete: 5, schema_error: 40, valid: 122 |

There are **no completed schema-invalid llguidance outputs** in this cohort. Its examples here concern completion; strict compiler rejection is a separate coverage issue.

## Selected examples

### XGrammar completes with the wrong root type

**Qwen/Qwen3-8B · benchmark-control-19 · `b7a3a94f3ccefc7f38591508`**

The schema requires an object, but the complete response is a JSON string. The validator rejects the root type. No compiler warning was recorded.

Observed output (abbreviated where marked):

```text
">// The JSON instance must include required fields: date, territory_id, power, scraped_at. It must include either file_urls or file_requests. It must have at least one file with url, path, checksum, and status. Here's a valid example.// {"
```

[Full schema](xgrammar-wrong-root/schema.json) · [Exact output](xgrammar-wrong-root/output.txt) · [Evidence and independent validation](xgrammar-wrong-root/evidence.json) · [Original raw record](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20261112T203524Z__structured_generation_headroom_full/raw/b7a3a94f3ccefc7f38591508/final.json)

### XGrammar omits a required property

**mistralai/Mistral-Small-24B-Instruct-2501 · benchmark-stress-44 · `3a8e2ad6c3ce09517c0fa5ca`**

The schema requires decorations[0].opacity. The generated decoration includes its other fields but omits opacity. The compiler warned that support for allOf with multiple options was ongoing.

Observed output fragment:

```text
{
  "target-scale": {
    "keep-ratio": true
  },
  "id": 1,
  "model": "tree",
  "orientation": {
    "x": 0,
    "y": 0,
    "z": 0
  },
  "position": {
    "x": 50,
    "y": 50,
    "z": 0
  },
  "scale": 1.0,
  "type": "decoration"
}
```

[Full schema](xgrammar-missing-opacity/schema.json) · [Exact output](xgrammar-missing-opacity/output.txt) · [Evidence and independent validation](xgrammar-missing-opacity/evidence.json) · [Original raw record](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20261112T203524Z__structured_generation_headroom_full/raw/3a8e2ad6c3ce09517c0fa5ca/final.json)

### XGrammar exhausts its budget on whitespace

**mistralai/Mistral-7B-Instruct-v0.3 · benchmark-control-04 · `aa124ceef39059fd4436d5aa`**

The unfinished shape object ends with 4,079 newline characters. Generation reaches 4,096 final tokens without EOS.

Observed output (abbreviated where marked):

```text
'{"shape": "circle", "radius**: 5.0**}**"' + "\n" × 4079
```

[Full schema](xgrammar-whitespace-loop/schema.json) · [Exact output](xgrammar-whitespace-loop/output.txt) · [Evidence and independent validation](xgrammar-whitespace-loop/evidence.json) · [Original raw record](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20261112T203524Z__structured_generation_headroom_full/raw/aa124ceef39059fd4436d5aa/final.json)

### llguidance exhausts its budget on the same shape task

**mistralai/Mistral-7B-Instruct-v0.3 · benchmark-control-04 · `30511d5a15fc8e50e4a3eeb2`**

The same model/task produces the identical malformed-looking unfinished prefix and 4,079 trailing newlines. Generation reaches 4,096 final tokens without EOS.

Observed output (abbreviated where marked):

```text
'{"shape": "circle", "radius**: 5.0**}**"' + "\n" × 4079
```

[Full schema](llguidance-whitespace-loop/schema.json) · [Exact output](llguidance-whitespace-loop/output.txt) · [Evidence and independent validation](llguidance-whitespace-loop/evidence.json) · [Original raw record](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20261112T203524Z__structured_generation_headroom_full/raw/30511d5a15fc8e50e4a3eeb2/final.json)

### Unconstrained decoding changes literal dotted keys into nesting

**mistralai/Mistral-7B-Instruct-v0.3 · benchmark-control-15 · `9267d3647a48ef7cecaf9895`**

The schema requires literal keys such as tracker_ignore_label.UNKNOWN and tracker_ignore_label.CAR under ros__parameters. The model instead creates a tracker_ignore_label object containing UNKNOWN and CAR. All eight required dotted keys are missing.

Observed output (abbreviated where marked):

```text
```json
{
  "/**": {
    "ros__parameters": {
      "tracker_ignore_label": {
        "UNKNOWN": true,
        "CAR": false,
        "PEDESTRIAN": false,
        "BICYCLE": false,
        "MOTORCYCLE": false,
        "BUS": false,
        "TRUCK": false,
        "TRAILER": false
      }
    }
  }
}
```
```

[Full schema](unconstrained-dotted-keys/schema.json) · [Exact output](unconstrained-dotted-keys/output.txt) · [Evidence and independent validation](unconstrained-dotted-keys/evidence.json) · [Original raw record](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20261112T203524Z__structured_generation_headroom_full/raw/9267d3647a48ef7cecaf9895/final.json)

### Unconstrained decoding reaches the token limit mid-document

**mistralai/Mistral-7B-Instruct-v0.3 · benchmark-stress-40 · `16c4a285d6974870f035ac2b`**

The model emits a long schema-like document beginning with $defs rather than finishing an instance. It reaches 4,096 final tokens and stops mid-string at repetition. This proves budget exhaustion, not an infinite loop.

Observed output (abbreviated where marked):

```text
```json
{
  "$defs": {
    "AgentMorpheusInput": {
      "description": "Inputs required by the Agent Morpheus pipeline.",
      "properties": {
        "scan": {
          "$ref": "#/$defs/ScanInfoInput"
     
[... omitted middle ...]
",
          "type": "number"
        },
        "beam_width": {
          "default": 1,
          "title": "Beam Width",
          "type": "integer"
        },
        "repetition
```

[Full schema](unconstrained-unfinished-document/schema.json) · [Exact output](unconstrained-unfinished-document/output.txt) · [Evidence and independent validation](unconstrained-unfinished-document/evidence.json) · [Original raw record](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20261112T203524Z__structured_generation_headroom_full/raw/16c4a285d6974870f035ac2b/final.json)

## Interpretation limits

- The historical scoring profile allowed single fenced JSON responses and disabled format assertion. The dotted-key example fails even after applying that documented wrapper handling. Avoid conflating wrapping with a schema failure.
- The existing XGrammar max_whitespace_cnt option was unset. The archived CPU review reports that setting it to one rejects the saved whitespace-loop prefix; it does not establish that a fresh GPU run would complete successfully. Whitespace prevention itself is not a new capability claim.
- The saved XGrammar wrong-root output was also accepted by the upstream parser including EOS in the prior CPU replay, supporting a schema-conversion issue rather than only an application-side validation difference.
- The selected completed violations were independently revalidated against their saved original schemas during this extraction. The three completion examples were checked for token_limit, 4,096 final tokens, and unparseable output. No GPU attempts were rerun.

[Original study review](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20261112T203524Z__structured_generation_headroom_full/analysis/headroom_review.json) · [Study specification](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/specs/structured_generation_headroom/EXPERIMENT.md)
