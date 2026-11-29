"""Summarize independently revalidated, locally synced runs; no remote reads."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
systems=['ours_local_masks','plain','xgrammar','xgrammar_any_order','llguidance','jsonformer']
names=['Ours','Unconstrained','XGrammar fixed order','XGrammar any order','llguidance strict','JSONformer (capped)']
inputs=['primary-analysis.json','supplemental-analysis.json','jsonformer-capped-primary-analysis.json','jsonformer-capped-supplemental-analysis.json']
rows=[]
for name in inputs:
    data=json.loads((HERE/name).read_text())
    raw=HERE/Path(data['raw_path']).name
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==data['raw_sha256']
    rows.extend(r for r in data['results'] if (r['system']=='jsonformer')==name.startswith('jsonformer-capped'))
tasks=[]
for name in ['docs/benchmark_contract_tasks/tasks.json','docs/v26_corpus_smoke/tasks.json']:
    tasks.extend(json.loads((ROOT/name).read_text())['tasks'])
by_id={t['id']:t for t in tasks}
by_pair={(r['id'],r['system']):r for r in rows}
assert len(rows)==len(by_pair)==180
assert all((t['id'],s) in by_pair for t in tasks for s in systems)
generation=[t for t in tasks if t['target_outcome']=='valid_task_completion']
summary={}
for system in systems:
    measured=[by_pair[t['id'],system] for t in generation]
    summary[system]=dict(valid=sum(r['schema_valid'] is True for r in measured),
        invalid=sum(r['schema_valid'] is False for r in measured),
        no_document=sum(r['schema_valid'] is None for r in measured),total=len(measured))
(HERE/'summary.json').write_text(json.dumps(dict(inputs=inputs,scope='Development stress suite, one greedy run per scored configuration',summary=summary,results=rows),indent=2)+'\n')
lines=['# Thirty-task GPU comparison — 26 November 2026','',
'Ours completed all **25 generation tasks with schema-valid JSON** and returned all **five expected compiler errors**. Unconstrained decoding and XGrammar any-order also completed all 25. This run does not establish superiority over either of those configurations.','',
'| System | Valid / 25 | Invalid completed JSON | No completed document |',
'|---|---:|---:|---:|']
for system,name in zip(systems,names):
    s=summary[system];lines.append(f"| {name} | {s['valid']} | {s['invalid']} | {s['no_document']} |")
lines += ['', '## Separating examples', '',
'| Task | Observation | Interpretation |','|---|---|---|',
'| D13: builder progress | Ours passes; llguidance consumes 2,048 tokens without finishing. Plain and both XGrammar modes pass. | Repeated whitespace, configuration-sensitive completion failure. |',
'| D17: nested installation/dependency report | Ours passes (301 generated tokens); fixed-order XGrammar and llguidance exhaust 2,048 tokens. Plain and any-order XGrammar pass. | Repeated whitespace, not evidence of unbounded recursive expansion. |',
'| D19: STAC metadata; D12-core-fields: extracted matching-field array | Ours passes; strict llguidance rejects `contains`. | Explicit compiler coverage difference. D12 is an extracted subschema, not whole-schema coverage. |',
'| T02: numeric telemetry | Ours passes; JSONformer rejects `integer`. | Upstream traversal/type support limitation. |',
'| T04: static references and array/object choice | Ours passes; strict llguidance rejects `oneOf`; JSONformer raises missing `type`. | Compiler/traversal limitation; both XGrammar modes and plain pass. |','',
'## Per-task conformance', '',
'✓ = valid completed document; budget = document token budget exhausted; error = no completed document (see raw error table below). Expected compiler-error tasks are excluded from this table.','',
'| Task | Ours | Plain | XG fixed | XG any | llguidance strict | JSONformer |','|---|---|---|---|---|---|---|']
for task in generation:
    cells=[]
    for system in systems:
        r=by_pair[task['id'],system]
        cells.append('✓' if r['schema_valid'] is True else 'invalid' if r['schema_valid'] is False else 'budget' if 'TOKEN_LIMIT' in (r['failure'] or '') else 'error')
    lines.append('| '+task['id']+' | '+' | '.join(cells)+' |')
lines += ['', '## Explicit failures', '', '| System | Task(s) | Error |','|---|---|---|']
groups={}
for r in rows:
    if by_id[r['id']]['target_outcome']!='valid_task_completion' or r['schema_valid'] is True:continue
    groups.setdefault((r['system'],r['failure'] or r['failure_code'] or 'invalid output'),[]).append(r['id'])
for (system,reason),ids in groups.items():lines.append('| '+system+' | '+', '.join(ids)+' | '+reason.replace('|','\\|').replace('\n',' ')+' |')
lines += ['', '## Expected rejection checks', '', '| Task | Expected and observed code (ours) |','|---|---|']
for t in tasks:
    if t['target_outcome']=='valid_task_completion':continue
    assert by_pair[t['id'],'ours_local_masks']['failure_code']==t['target_outcome']
    lines.append(f"| {t['id']} | {t['target_outcome']} |")
lines += ['', '## Configuration and limits', '',
'- Same RTX 4090, Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, greedy decoding, reasoning off, 2,048-token document budget. Compiler: 8,192 output bytes, 16 significant decimal digits, orders −12 through 12.',
'- XGrammar 0.2.8 (`strict_mode=False`, both key orders); llguidance 1.9.1 (`lenient=false`, `coerce_one_of=false`); JSONformer 0.12.0; Transformers 4.57.1. These are pinned configurations, not a claim about every available setting or current release.',
'- JSONformer scored files are `jsonformer-capped-*.json`: native prompts/traversal, numeric mask aligned to Qwen padded vocabulary, 256 tokens per string/number, native 10-item array cap. Internal numeric retries are retained and logged; the harness does not retry tasks. Other JSONformer rows are diagnostic and excluded from the scored totals.',
'- Earlier JSONformer attempts are retained: the initial numeric-vocabulary mismatch was an integration error; the wide-array attempt exhausted its budget on optional image records. Neither is counted as a failure in the scored configuration.',
'- No invalid completed documents were observed in any scored system. Unsupported-keyword warnings do not automatically count as invalid output.',
'- Whitespace-loop failures may be avoidable with baseline whitespace restrictions. Any-order XGrammar already avoids the fixed-order failure here. No fundamental impossibility or universal performance advantage is established.',
'- The 24 primary cases preserve original schemas/tasks; supplemental prompts are authored, with five unchanged whole schemas and one explicitly extracted subschema. This is development feedback, not representative or held-out benchmark coverage.',
'- All 91 native valid/invalid fixture probes passed on Mac and Linux. No generation task was rejected by our compiler for regex support. Broader regex implementation is not needed for this suite.',
'- Raw GPU artifacts were synced locally before independent revalidation. Semantic quality is secondary; serial timing is not serving throughput.',
'- Frozen compiler/runtime source: `41952d73`. Scored JSONformer adapter: `78092c59`; per-file hashes and actual package versions are in raw reports. Full run specification: [gpu_30_task_comparison.md](../../../docs/gpu_30_task_comparison.md).','']
(HERE/'README.md').write_text('\n'.join(lines))
print(json.dumps(summary,indent=2))
