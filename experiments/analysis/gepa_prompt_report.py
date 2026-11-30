"""Render synced GEPA development evidence separately from model-screen results.

python -m experiments.analysis.gepa_prompt_report [ROOT]
Only ROOT/report is written. No scoring or raw measurement is changed.
"""
import argparse
import hashlib
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import shutil
from urllib.parse import quote

DEFAULT_ROOT = Path('experiments/results/20261130_prompt_gepa')


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def events(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    result = []
    for index, line in enumerate(lines):
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            # A concurrent sync can expose an unfinished final event.
    return result


def evaluation_selection(name, manifest):
    """Explicit manifest IDs first; legacy cohort names encode the confirmed plan."""
    if isinstance(manifest.get('selected_ids'), list):
        return manifest['selected_ids'], 'Manifest selected_ids'
    if name.startswith('original60-'):
        return manifest.get('split', {}).get('confirmation'), 'Original 60 · legacy original60- name selects manifest confirmation split'
    if name.startswith('screen-'):
        return manifest.get('split', {}).get('screen'), 'Fixed screen · legacy screen- name selects manifest screen split'
    return None, 'Selection unknown: no selected_ids or recognized legacy cohort prefix'


def summarize(directory):
    manifest = read(directory / 'manifest.json', {})
    frozen = read(directory / 'optimizer/frozen_candidate.json', {})
    history = events(directory / 'optimizer/events.jsonl')
    review = read(directory / 'source_review.json', {})
    decisions = review.get('decisions', [])
    documents = []
    for path in sorted(directory.glob('documents/*/result.json')):
        row = read(path)
        score = row.get('optimizer_semantic') or {}
        matches = [d for d in decisions if d.get('task_id') == row.get('id')
                   and d.get('raw_result_sha256') == hashlib.sha256(path.read_bytes()).hexdigest()
                   and review.get('manifest_sha256') == manifest.get('task_manifest_sha256')
                   and review.get('manifest_sha256') is not None]
        decision = matches[0] if len(matches) == 1 else None
        documents.append(dict(task=row.get('id'), document=path.parent.name,
                              source_review=decision, reviewed_semantic=decision.get('decision') if decision else None,
                              status=row.get('status'), schema_valid=row.get('schema_valid'),
                              automatic_semantic=score.get('passed') if isinstance(score, dict) else None))
    stage = manifest.get('stage')
    selected_ids, selection_label = evaluation_selection(directory.name, manifest)
    screen_ids = selected_ids or []
    grouped = Counter(d['task'] for d in documents)
    eligible = [d for d in documents if d['task'] in screen_ids and grouped[d['task']] == 1]
    screen = None
    if stage == 'evaluate' and selected_ids is not None:
        screen = dict(selection=selection_label, scheduled=len(screen_ids), observed=len(eligible),
                      pending=len(set(screen_ids) - {d['task'] for d in documents}),
                      duplicate_task_ids=[t for t,n in grouped.items() if n > 1],
                      unexpected_task_ids=[t for t in grouped if t not in screen_ids],
                      schema_pass=sum(d['schema_valid'] is True for d in eligible),
                      automatic_pass=sum(d['automatic_semantic'] is True for d in eligible),
                      automatic_fail=sum(d['automatic_semantic'] is False for d in eligible),
                      automatic_unresolved=sum(d['automatic_semantic'] is None for d in eligible),
                      reviewed_pass=sum(d['reviewed_semantic'] == 'pass' for d in eligible),
                      reviewed_fail=sum(d['reviewed_semantic'] == 'fail' for d in eligible),
                      reviewed_unknown=sum(d['reviewed_semantic'] not in ('pass','fail') for d in eligible),
                      source_review='Exact raw-result and manifest hash matches only; automatic counts unchanged')
    return dict(name=directory.name, manifest=manifest, stage=stage,
                metric_calls=frozen.get('metric_calls',sum(e.get('kind')=='evaluation' for e in history)),
                reflection_calls=frozen.get('reflection_calls',len(list(directory.glob('reflection/*.json')))),
                saved_documents=len(documents), distinct_tasks=len(grouped),
                validation_denominator=len(frozen.get('validation_ids', manifest.get('split',{}).get('validation',[]))),
                validation_score=frozen.get('validation_score'), candidates=frozen.get('candidates',[]),
                validation_scores=frozen.get('validation_scores',[]),
                frozen_candidate=frozen.get('candidate'), events=history, documents=documents,
                source_review=review if review else None,
                evaluation=screen,
                screen=screen if directory.name.startswith('screen-') else None,
                selection_label=selection_label, completed=(directory/'completed.json').exists())


def text(value):
    return escape(value if isinstance(value,str) else json.dumps(value,indent=2,ensure_ascii=False))


def details(title, value):
    return '<details><summary>'+escape(title)+'</summary><pre>'+text(value)+'</pre></details>'


def page(title, body):
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'''+escape(title)+'''</title><style>
body{font:15px/1.6 system-ui,sans-serif;background:#f2f5f9;color:#19364c;max-width:1400px;margin:auto;padding:24px}h1{font-size:30px}h2{margin-top:0}section,article{background:white;border:1px solid #dce4ee;border-radius:10px;padding:22px;margin:20px 0}a{color:#1762a1}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #dce4ee}th{background:#edf3f8}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:600px;overflow:auto;font-size:12px;background:#f3f6fa;padding:14px}details{margin:12px 0;border:1px solid #dce4ee;border-radius:7px;padding:12px}summary{cursor:pointer;font-weight:600}.notice{border-left:5px solid #d6a73b;background:#fff9e9}.muted{color:#617585;font-size:13px}.scroll{overflow:auto}</style><body><a href="/">Results home</a> · <a href="/gepa-results">GEPA overview</a><h1>'''+escape(title)+'</h1>'+body+'</body></html>'


def build(root):
    out = root/'report'
    out.mkdir(parents=True,exist_ok=True)
    reports = [summarize(d) for d in sorted(root.iterdir()) if d.is_dir() and d.name!='report' and (d/'manifest.json').exists()]
    def raw_link(path):
        relative=path.relative_to(root)
        target=out/'raw'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        return '/gepa-report/raw/'+quote(relative.as_posix())
    def link(path,label):
        return '<a href="'+raw_link(path)+'">'+escape(label)+'</a>' if path.exists() else escape(label+' · not synced')
    body='<section class="notice"><h2>Three different quantities</h2><p><b>GEPA metric calls</b> are development evaluations and can repeat tasks and candidates. They are not independent benchmark successes. <b>Validation score</b> is the optimizer’s automatic development score over the stated validation set (currently four tasks). <b>Evaluation cohorts</b> use explicitly selected tasks: the fixed 12-task screen or the original 60-task suite; it is not the validation score or a source-reviewed semantic result.</p><p>Source review is shown separately only when a saved decision matches the exact result and task manifest hashes. No new semantic adjudication is performed here. The earlier best 12-task result is a separate experiment and is not pooled into this page.</p></section>'
    body+='<p class="muted">Generated from locally synced evidence at '+datetime.now(timezone.utc).isoformat()+'. Refresh after the report is regenerated.</p>'
    for report in reports:
        directory=root/report['name'];m=report['manifest'];body+='<section><h2>'+escape(report['name'])+'</h2><p>'+escape(str(m.get('model')))+' · '+escape(str(m.get('weight_precision')))+' · schema context '+escape(str(m.get('schema_context')))+' · '+('completed marker present' if report['completed'] else 'partial / no completion marker')+'</p>'
        body+='<p>'+link(directory/'manifest.json','Manifest')+' · '+link(directory/'startup.json','Startup')+' · '+link(directory/'optimizer/frozen_candidate.json','Frozen candidate')+' · '+link(directory/'optimizer/events.jsonl','Optimizer events')+'</p>'
        if report['stage']=='optimize':
            body+=f'<p><b>{report["metric_calls"]}</b> metric calls · <b>{report["reflection_calls"]}</b> reflection calls · {report["saved_documents"]} saved document records over {report["distinct_tasks"]} distinct tasks.</p>'
            body+='<p>Optimizer automatic validation score: <b>'+escape(str(report['validation_score'] if report['validation_score'] is not None else 'not yet recorded'))+'</b> · validation denominator '+str(report['validation_denominator'])+'. Source-reviewed optimizer score: unknown.</p>'
            scores=report['validation_scores']
            if scores and report['validation_score'] is not None:
                delta=report['validation_score']-scores[0]
                body+='<p>Change from seed candidate: <b>'+format(delta,'+.3f')+'</b> automatic development score'+(' (no improvement).' if delta==0 else '.')+'</p>'
            for i,candidate in enumerate(report['candidates']):
                scores=report['validation_scores'];body+=details('Retained candidate '+str(i)+' · automatic validation score '+str(scores[i] if i<len(scores) else 'not recorded'),candidate)
            body+='<h3>Optimizer event history</h3>'
            for i,event in enumerate(report['events']):
                label=f'Event {i+1}: {event.get("kind", "unknown")}'
                if event.get('task_id'):label+=' · '+event['task_id']
                body+=details(label,event)
            for path in sorted((directory/'reflection').glob('*.json')):
                body+='<p>'+link(path,'Exact reflection prompt + response '+path.stem)+'</p>'
        else:
            screen=report['evaluation']
            body+='<h3>'+escape(report['selection_label'])+'</h3>'+details('Evaluation counts (automatic and source review separate)',screen)
            if screen is None:body+='<p>Scheduled denominator unknown. Saved documents remain inspectable; no accuracy denominator inferred from their count.</p>'
            if screen:body+=f'<p>{screen["observed"]} unique completed records / {screen["scheduled"]} scheduled tasks; {screen["pending"]} not yet observed. Schema passes: {screen["schema_pass"]}; automatic semantic passes: {screen["automatic_pass"]}, failures: {screen["automatic_fail"]}, unresolved: {screen["automatic_unresolved"]}.</p>'
            if screen:body+=f'<p><b>Separate source review:</b> {screen["reviewed_pass"]} passes, {screen["reviewed_fail"]} failures, {screen["reviewed_unknown"]} unknown among {screen["observed"]} observed documents. This does not overwrite automatic results.</p>'
        if report['source_review']:
            body+='<p>'+link(directory/'source_review.json','Saved source review with reasons and evidence')+'</p>'
        body+='<h3>Saved documents</h3><div class="scroll"><table><tr><th>Record</th><th>Task</th><th>Outcome</th><th>Schema valid</th><th>Automatic semantic</th><th>Source reviewed</th><th>Inspect</th></tr>'
        for doc in report['documents']:
            p=directory/'documents'/doc['document']/'result.json';r=read(p);slug=report['name']+'-'+doc['document']+'.html'
            detail='<p>'+link(p,'Exact raw result JSON')+' · '+link(p.parent/'reservation.json','Reserved task/template')+'</p>'
            for key in ['original_input','schema','output','partial_output','optimizer_semantic','semantic_score','error']:
                if key in r:detail+=details(key,r[key])
            if doc['source_review']:detail+=details('Separate source review (exact saved-result match)',doc['source_review'])
            for i,call in enumerate(r.get('calls',[])):
                detail+=details('Model call '+str(i+1)+' · exact recorded prompt',call.get('input_text',call.get('prompt','Not recorded')))
                detail+=details('Model call '+str(i+1)+' · response',call.get('text',call.get('output','Not recorded')))
                if call.get('mask_metrics'):detail+=details('Model call '+str(i+1)+' · mask measurements',call['mask_metrics'])
            (out/slug).write_text(page(report['name']+' / '+str(doc['task'])+' / '+doc['document'],detail))
            body+='<tr>'+''.join('<td>'+text(doc[k])+'</td>' for k in ['document','task','status','schema_valid','automatic_semantic','reviewed_semantic'])+'<td><a href="/gepa-report/'+quote(slug)+'">Prompt + output</a></td></tr>'
        body+='</table></div></section>'
    (out/'index.html').write_text(page('GEPA prompt optimization · live evidence',body))
    (out/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=DEFAULT_ROOT)
    args=parser.parse_args();report=build(args.root)
    print(json.dumps([{k:r[k] for k in ['name','metric_calls','reflection_calls','saved_documents','evaluation']} for r in report],indent=2))
