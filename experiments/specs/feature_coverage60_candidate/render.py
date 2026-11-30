"""Render the frozen CPU evidence into a standalone, escaped inspection page."""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
manifest = json.loads((HERE / 'tasks.json').read_text())
prepared = {r['id']: r for r in json.loads((HERE / 'runtime_preflight.json').read_text())['results']}
labels = {
    'xgrammar_rejection': 'Compiler rejection',
    'xgrammar_admits_invalid': 'Compiles; admits invalid document',
    'shared_coverage_control': 'Shared-coverage control',
}

def esc(value):
    return html.escape(str(value), quote=True)

def block(title, value):
    text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False)
    return f'<details><summary>{esc(title)}</summary><pre>{esc(text)}</pre></details>'

rows = []
for index, task in enumerate(manifest['tasks'], 1):
    item = prepared[task['id']]
    reference_ok = item['reference_runtime']['accepted_value']
    reference_label = 'Exact reference reachable' if reference_ok else 'String ID alternative only — see caveat'
    probe = task.get('enforcement_probe') or {}
    details = block('Original source / task context', task['input_text'])
    details += block('Original schema', task['schema'])
    details += block('Original reference instance', task['reference'])
    details += block('XGrammar compiler diagnostic', task['xgrammar'])
    if probe.get('admitted_invalid'):
        details += block('Independently invalid instances admitted by XGrammar through EOS', probe['admitted_invalid'])
    details += block('Our native preparation and reference / invalid-instance fixture checks', item)
    details += block('Original source provenance and hashes', {k: task[k] for k in ('provenance', 'schema_sha256', 'input_sha256', 'reference_sha256') if k in task})
    if not reference_ok:
        details += block('Source-equivalent string ID diagnostic; numeric limitation retained', json.loads((HERE / 'large_identifier_diagnostic.json').read_text()))
    rows.append(f'''<tr data-kind="{esc(task['contrast'])}" id="{esc(task['id'])}"><td>{index}</td>
<td><strong>{esc(task['id'])}</strong><br><small>{esc(task['suite'])}</small>{details}</td>
<td>{esc(', '.join(task['active_feature_tags']))}</td>
<td><span class="pill {esc(task['contrast'])}">{esc(labels[task['contrast']])}</span></td>
<td>Prepared ✓<br>{esc(reference_label)}</td></tr>''')

page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>60 external tasks: feature coverage candidate</title><style>
:root{font-family:system-ui,sans-serif;color:#162136;background:#f6f8fc}body{max-width:1550px;margin:auto;padding:30px}h1{font-size:30px;margin-bottom:8px}p{line-height:1.5;max-width:1100px}.cards{display:flex;gap:16px;flex-wrap:wrap;margin:24px 0}.card{background:white;padding:18px 24px;border:1px solid #dbe2ed;border-radius:10px}.card strong{font-size:30px;display:block}.notice{padding:16px 22px;border-left:5px solid #d79616;background:#fff7dc;margin:18px 0}.notice li{margin:9px 0}table{width:100%;border-collapse:collapse;background:white;table-layout:fixed}th{text-align:left;background:#eaf0f8;position:sticky;top:0}th,td{padding:13px;border-bottom:1px solid #dbe2ed;vertical-align:top;overflow-wrap:anywhere}th:nth-child(1){width:3%}th:nth-child(2){width:43%}th:nth-child(3){width:20%}th:nth-child(4){width:17%}th:nth-child(5){width:17%}small{color:#526277}summary{cursor:pointer;color:#164d93;font-size:13px;margin:9px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5fa;padding:12px;max-height:650px;overflow:auto;font-size:12px;line-height:1.5}.pill{display:inline-block;padding:5px 8px;border-radius:6px;font-size:13px}.xgrammar_rejection{background:#eee5fa}.xgrammar_admits_invalid{background:#ffe6dd}.shared_coverage_control{background:#e2f1eb}input,select{padding:10px;font-size:15px;border:1px solid #bdcada;border-radius:6px;margin:0 8px 18px 0}input{width:380px;max-width:80%}[hidden]{display:none}a{color:#164d93}
</style><h1>60 external tasks: feature coverage candidate</h1>
<p>Unchanged Benchson create-by-description and mdonigian extraction tasks. Curated, development-exposed, CPU-only evidence: this is a feature-coverage stress suite, not a representative or held-out evaluation. No model generation accuracy or speed is claimed.</p>
<div class="cards"><div class="card"><strong>60 / 60</strong>Our Qwen tokenizer preparations</div><div class="card"><strong>2</strong>XGrammar compilation rejections</div><div class="card"><strong>28</strong>XGrammar admits an invalid instance</div><div class="card"><strong>30</strong>Shared-coverage controls</div></div>
<div class="notice"><ul>
<li><strong>Only 2 actual rejections among 556 audited source tasks.</strong> Both concern integer-bound conversion. The 28 other contrast cases compile successfully but admit independently invalid instances through EOS. These are language-membership diagnostics, not observed model failures.</li>
<li><strong>Reference reachability: 59 exact + 1 explicit alternative.</strong> Clearbit sp_18 has a 19-digit numeric Twitter ID outside our current 16-significant-digit execution profile. The original union permits the same ID as a string, which is reachable and schema-valid. The original numeric reference is preserved; general 19-digit numeric support is not claimed.</li>
<li><strong>Semantic scoring integration is pending.</strong> 34 IDs require executable rubric adapters; 26 original-workload rubrics require identity-preserving ID aliases. Source-review specifications exist for all 60. This candidate is not yet ready for final scored GPU evaluation.</li>
<li><strong>Coverage is incomplete.</strong> No qualifying examples here for dependentRequired, contains/minContains/maxContains, propertyNames, prefixItems, unevaluated closures, or activated recursive references.</li>
<li><strong>Settings:</strong> XGrammar 0.2.8, any_order=False, strict_mode=False, one compiler thread, cache disabled, CPU byte-vocabulary EOS membership. Our native preflight uses pinned Qwen3-8B tokenizer, mask 2, scripted fixtures; 28 invalid targets are blocked or unreachable, not a universal proof.</li>
</ul></div>
<p>Sources: 37 mdonigian, 20 Benchson train, 3 Benchson test. 26 tasks overlap the original 60. Schema, input, reference, diagnostics and source hashes are expandable below.</p>
<input id="search" aria-label="Search tasks" placeholder="Search ID or feature"><select id="stratum" aria-label="Filter evidence"><option value="">All evidence strata</option><option value="xgrammar_rejection">Compiler rejection (2)</option><option value="xgrammar_admits_invalid">Admits invalid instance (28)</option><option value="shared_coverage_control">Shared controls (30)</option></select><span id="count">60 tasks</span>
<table><thead><tr><th>#</th><th>Task and inspectable evidence</th><th>Activated feature tags</th><th>XGrammar evidence</th><th>Our CPU checks</th></tr></thead><tbody>''' + '\n'.join(rows) + '''</tbody></table>
<script>
const search=document.getElementById('search'),stratum=document.getElementById('stratum');
function filter(){let n=0;for(const row of document.querySelectorAll('tbody tr')){const show=(!stratum.value||row.dataset.kind===stratum.value)&&row.textContent.toLowerCase().includes(search.value.toLowerCase());row.hidden=!show;n+=show;}document.getElementById('count').textContent=n+' tasks';}
search.addEventListener('input',filter);stratum.addEventListener('change',filter);
</script></html>'''
(HERE / 'index.html').write_text(page)
print(f'Rendered {len(rows)} rows to {HERE / "index.html"}')
