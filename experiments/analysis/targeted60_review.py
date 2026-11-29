"""Create an inspection index from locally synced, unchanged result artifacts."""
import argparse
import html
import json
import re
from pathlib import Path

SYSTEMS = {'ours': 'Ours', 'xgrammar_ordered': 'XGrammar', 'llguidance': 'llguidance', 'unconstrained': 'Unconstrained'}
GROUPS = {'review': 'Needs semantic review', 'facts': 'Failed reference-fact checks', 'invalid': 'Schema-invalid or malformed JSON', 'timeout': 'Unfinished generation', 'rejected': 'Compiler rejection'}

def esc(value):
    return html.escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2))

def json_view(value, encoded=False):
    """Indent lexical tokens without rounding numbers or rewriting string values."""
    raw = value if encoded and isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    try:
        json.loads(raw)
    except (ValueError, TypeError):
        return '<p class="hint">Raw text — not a complete JSON value. Whitespace is preserved.</p><pre class="raw">' + esc(raw) + '</pre>'
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[{}\[\],:]', raw)
    lines, line, depth = [], '', 0
    for i, token in enumerate(tokens):
        following = tokens[i+1] if i+1 < len(tokens) else ''
        if token in ('}', ']'):
            depth -= 1
            if line.strip(): lines.append(line)
            line = '  ' * depth
        if not line: line = '  ' * depth
        kind = 'key' if token.startswith('"') and following == ':' else 'string' if token.startswith('"') else 'literal' if token in ('true', 'false', 'null') else 'number' if token[0] in '-0123456789' else 'punct'
        line += '<span class="' + kind + '">' + esc(token) + '</span>'
        if token == ':': line += ' '
        if token in ('{', '[', ','):
            lines.append(line); line = ''
            if token in ('{', '['): depth += 1
    if line: lines.append(line)
    return '<pre class="json">' + ''.join('<span class="line">'+line+'</span>' for line in lines) + '</pre>'

REASONS = {
    'missing_reference_fact': 'A source/reference fact is missing',
    'reference_fact_mismatch': 'The value differs from the reference',
    'collection_cardinality': 'The number of items differs',
    'unordered_values_differ': 'The collection contains different values',
    'array_required': 'An expected array is missing or has the wrong type',
}

def issue_card(issue):
    reason = issue.get('reason', '')
    disposition = issue.get('disposition', 'review')
    label = 'Failed fact check' if disposition == 'fail' else 'Needs review'
    path = issue.get('path') or '(document root)'
    actual = '<p class="absent">Field absent</p>' if reason == 'missing_reference_fact' else json_view(issue.get('actual'))
    return ('<article class="issue '+disposition+'"><header><span class="badge">'+label+'</span><code>'+esc(path)+'</code></header>'
            + '<p>'+esc(REASONS.get(reason, reason))+'</p><div class="values"><section><h4>Expected / reference</h4>'
            +json_view(issue.get('expected'))+'</section><section><h4>Actual output</h4>'+actual+'</section></div></article>')

def build(root):
    overview = json.loads((root / 'website.json').read_text())
    buckets = {s: {g: [] for g in GROUPS} for s in SYSTEMS}
    reviewed = []
    for task in overview['tasks']:
        detail = json.loads((root / 'tasks' / (task['id'] + '.json')).read_text())
        for system in SYSTEMS:
            record = next(r for r in detail['records'] if r['system'] == system and r['repetition'] == 2 and r['condition'] == 'resident')
            status = record['status']
            if status.startswith('not_run_known_'):
                originals = [r for r in detail['records'] if r['system'] == system and not r['status'].startswith('not_run_') and r['status'] != 'interrupted']
                if originals:
                    record = min(originals, key=lambda r: (r['repetition'], r['condition'] != 'cold'))
            semantic = record['semantic_score'].get('status')
            if record['semantic_score'].get('adjudication'):
                reviewed.append((task['id'], system, record['semantic_score']))
            groups = []
            if status in ('valid_completion', 'schema_invalid') or record['semantic_score'].get('adjudication'):
                if semantic == 'unscored': groups.append('review')
                if semantic == 'semantic_fail': groups.append('facts')
            if status in ('schema_invalid', 'invalid_json'): groups.append('invalid')
            if 'loop' in status or 'deadline' in status or 'timeout' in status: groups.append('timeout')
            if 'rejection' in status: groups.append('rejected')
            for group in groups:
                buckets[system][group].append((task['id'], record))
    parts = ['''<!doctype html><meta charset="utf-8"><title>Review and failure artifacts · 60 tasks</title>
<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#182a3c;background:#f7f9fc}a{color:#1758a4}table{border-collapse:collapse;width:100%;background:white}td,th{padding:10px;border:1px solid #dce3ec;text-align:left}details{background:white;padding:12px;margin:10px 0;border:1px solid #dce3ec;border-radius:6px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:500px;overflow:auto;font-size:13px}h2{margin-top:45px}nav{line-height:2}small{color:#536478}
pre{font:14px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace;tab-size:2;background:#f5f7fb;border-radius:6px;padding:14px;margin:8px 0;max-height:560px}pre.json{counter-reset:line;padding-left:0}.line{display:block;min-height:1.65em;padding-left:4em;position:relative}.line:before{counter-increment:line;content:counter(line);position:absolute;left:0;width:3em;text-align:right;color:#8b96a8;font-size:12px;user-select:none}.key{color:#1659a0;font-weight:600}.string{color:#167147}.number{color:#8d3daf}.literal{color:#a44e19}.punct{color:#657087}.issue{border:1px solid #e1e5ee;border-left:4px solid #cc8c19;border-radius:7px;padding:16px;margin:16px 0}.issue.fail{border-left-color:#b94158}.issue header{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.issue code{font-size:15px;overflow-wrap:anywhere}.badge{font-size:12px;font-weight:700;border-radius:5px;background:#fff0c9;color:#76530b;padding:5px 9px}.fail .badge{background:#fce5e9;color:#9c243b}.values{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}.values section{min-width:0}h4{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#59677c;margin:8px 0}.hint,small{font-size:13px}.absent{font-style:italic;color:#a1374c;background:#fff0f2;padding:16px}.diagnostic{border-left:4px solid #b94158;background:#fff6f7;padding:14px;margin:10px 0}.diagnostic p{white-space:pre-wrap;overflow-wrap:anywhere}.raw{white-space:pre;overflow:auto}@media(max-width:750px){.values{grid-template-columns:1fr}body{padding:0 12px}table{font-size:12px}}
</style>
<h1>Review and failure artifacts</h1><p><a href="/targeted60-results">← Results dashboard</a></p>
<p>Qwen3-8B · reasoning off · all four systems. One representative result per task/system: repetition 3, cached condition. Known-loop/rejection skips link back to the original observed record. All three repetitions and both cache conditions remain available in each task's full results.</p>
<p><b>Review is not failure.</b> Reference-fact failures are separate from JSON Schema violations. Rejections and unfinished outputs are not counted as completed-but-invalid documents. Categories can overlap: a schema-invalid document may also need semantic review.</p>''']
    parts.append('<table><tr><th>System</th>' + ''.join('<th>'+v+'</th>' for v in GROUPS.values()) + '</tr>')
    for system, label in SYSTEMS.items():
        parts.append('<tr><th>'+label+'</th>'+''.join(f'<td><a href="#{system}-{g}">{len(buckets[system][g])}</a></td>' for g in GROUPS)+'</tr>')
    parts.append('</table>')
    parts.append('<h2>Completed source-answer review</h2><p>User decisions and assistant source audits from 2026-11-29. Factual correctness is judged independently of schema validity. Applies only to reviewed outputs and identical payloads; original automated scores and superseded decisions remain available.</p><table><tr><th>Task</th><th>System</th><th>Final decision</th><th>Original automated decision</th><th>Review rationale</th></tr>')
    for task_id, system, score in reviewed:
        parts.append(f'<tr><td><a href="/targeted60-results#task={task_id}">{task_id}</a></td><td>{SYSTEMS[system]}</td><td>{"Pass" if score["passed"] else "Fail"}</td><td>{esc(score.get("automated_status"))}</td><td>{esc(score["adjudication"]["reason"])}</td></tr>')
    parts.append('</table>')
    for system, label in SYSTEMS.items():
        parts.append(f'<h2>{label}</h2>')
        for group, title in GROUPS.items():
            cases = buckets[system][group]
            parts.append(f'<h3 id="{system}-{group}">{title} ({len(cases)})</h3>')
            if not cases: parts.append('<p>None in this representative comparison.</p>')
            for task_id, r in cases:
                parts.append(f'<details><summary>{esc(task_id)} · {esc(r["status"])}</summary><p><a href="/targeted60-results#task={task_id}">Schema, source, reference and all systems/repetitions</a> · <a href="/targeted60-report/tasks/{task_id}.json">Full saved task artifact</a></p>')
                parts.append(f'<small>Displayed record: repetition {r["repetition"]+1}, {esc(r["condition"])} · {esc(r["source"])}</small>')
                issues = r['semantic_score'].get('issues', [])
                if r['semantic_score'].get('adjudication'):
                    parts.append('<p><b>Source audit: semantic failure.</b> The original automated diagnostic flags are retained below for audit.</p>')
                if group in ('review', 'facts'):
                    parts.extend(issue_card(issue) for issue in issues)
                for diagnostic in r['validation_errors']:
                    path = '/' + '/'.join(str(x) for x in diagnostic.get('path', []))
                    parts.append('<article class="diagnostic"><header><b>Schema violation · '+esc(diagnostic.get('keyword', 'validation'))+'</b> <code>'+esc(path if path != '/' else '(document root)')+'</code></header><p>'+esc(diagnostic.get('message', diagnostic))+'</p></article>')
                for title, value in [('Error / rejection',r['error']),('Complete output',r['output']),('Partial output',r['partial_output'])]:
                    if value:
                        parts.append('<details><summary>'+title+'</summary>'+json_view(value, encoded=isinstance(value, str)))
                        parts.append('<details><summary>Original saved text</summary><pre class="raw">'+esc(value)+'</pre></details></details>')
                parts.append('</details>')
    (root / 'review.html').write_text('\n'.join(parts))
    print(json.dumps({s:{g:len(v) for g,v in groups.items()} for s,groups in buckets.items()},indent=2))

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);build(parser.parse_args().report)
