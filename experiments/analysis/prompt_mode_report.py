"""Local-only report of immutable, synced prompt-mode factorial outputs."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import statistics
import re

from experiments.analysis.optimization_semantic_report import evaluate, read
from implementation.targeted_semantic_scoring import score


def _unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError('Duplicate '+label)


def _require(actual, expected, label):
    if actual != expected:
        raise ValueError(f'{label} mismatch: {actual!r} != {expected!r}')


def _summary(rows, scheduled):
    latency = [r['output_latency_seconds'] for r in rows if isinstance(r.get('output_latency_seconds'),(int,float))]
    return dict(observed=len(rows),pending=scheduled-len(rows),
        schema=dict(Counter(r['schema'] for r in rows)), semantic=dict(Counter(r['semantic'] for r in rows)),
        reviewed_semantic=dict(Counter(r.get('reviewed_semantic',r['semantic']) for r in rows)),
        source_reviewed=sum(r.get('source_review') is not None for r in rows),
        outcomes=dict(Counter(r['status'] for r in rows)),
        output_latency_seconds=dict(measured=len(latency),median=statistics.median(latency) if latency else None,
                                    total=sum(latency) if latency else None))


def build_report(root, spec_path, *, scorer=score, source_review=None):
    root, spec_path = Path(root), Path(spec_path)
    spec=read(spec_path)
    _unique(spec['tasks'],'scheduled tasks')
    _unique([c['id'] for c in spec['configs']],'config IDs')
    tasks_path=Path(spec['task_manifest'])
    _require(hashlib.sha256(tasks_path.read_bytes()).hexdigest(),spec['task_manifest_sha256'],'Task manifest hash')
    task_rows=read(tasks_path)['tasks']
    _unique([t['id'] for t in task_rows],'task manifest IDs')
    tasks={t['id']:t for t in task_rows}
    if not set(spec['tasks']) <= tasks.keys():
        raise ValueError('Unknown scheduled task')
    reviews=read(Path(spec['reviews'])).get('decisions',[])
    overlay={}
    if source_review is not None:
        for decision in read(Path(source_review))['decisions']:
            key=(decision['task'],decision['output_sha256'])
            if key in overlay:
                raise ValueError('Duplicate source review: '+str(key))
            overlay[key]=decision
    configurations={}
    checks=('model','model_revision','source_revision','reasoning','seed','repetitions','retries',
            'generation_seconds','prompt_style','cross_document_kv','within_document_kv','task_manifest_sha256')
    for config in spec['configs']:
        directory=root/config['id']; manifest_path=directory/'manifest.json'
        files=sorted((directory/'evaluations').glob('*.json'))
        records={}
        if not manifest_path.exists():
            if files:
                raise ValueError('Evaluations without manifest: '+config['id'])
        else:
            manifest=read(manifest_path)
            for key in checks:
                _require(manifest.get(key),spec.get(key),config['id']+'/'+key)
            for key in ('interface','schema_context','decoding'):
                _require(manifest.get(key),config[key],config['id']+'/'+key)
            _require(manifest.get('tasks'),spec['tasks'],config['id']+'/tasks')
            for path in files:
                row=read(path); task_id=row['id']
                if task_id in records:
                    raise ValueError('Duplicate result: '+config['id']+'/'+task_id)
                if task_id not in spec['tasks']:
                    raise ValueError('Unscheduled result: '+task_id)
                _require(row.get('system'),'ours',task_id+'/system')
                for key in ('schema_context','decoding'):
                    _require(row.get(key),config[key],task_id+'/'+key)
                # Interrupted reservations predate execution and lack these fields.
                for key,expected in (('generation_interface',config['interface']),('reasoning',False),('seed',spec['seed']),('retries',0)):
                    if row.get('status')!='interrupted' or key in row:
                        _require(row.get(key),expected,task_id+'/'+key)
                if 'mask_mode' in row:
                    _require(row['mask_mode'],spec.get('mask_mode',2),task_id+'/mask_mode')
                if row.get('generation_ran') is True:
                    if 'schema' not in row or 'original_input' not in row:
                        raise ValueError('Generated result lacks schema/input identity: '+task_id)
                result=evaluate(row,tasks[task_id],reviews,scorer=scorer)
                decision=overlay.get((task_id,result['output_sha256']))
                result.update(reviewed_semantic=result['semantic'],source_review=None)
                if decision is not None:
                    # Review files identify the input using the frozen benchmark's
                    # hash convention; the report also keeps its own canonical hash.
                    expected_input_hash=tasks[task_id].get('input_sha256',result['input_sha256'])
                    _require(decision['input_sha256'],expected_input_hash,task_id+'/review input')
                    statuses={'semantic_pass':'pass','semantic_fail':'fail','needs_review':'needs_review','unavailable':'unavailable'}
                    reviewed=statuses[decision['status']]
                    if reviewed=='pass' and result['parse_status']!='parsed':
                        raise ValueError('Cannot promote a missing document: '+task_id)
                    result.update(reviewed_semantic=reviewed,source_review=decision)
                result.update(output=row.get('output'),schema_document=tasks[task_id]['schema'],
                    original_input=tasks[task_id]['input'],source=tasks[task_id].get('source'),
                    calls=[{k:c.get(k) for k in ('conversation_messages','input_text','text','mask_metrics','seconds')} for c in row.get('calls',[])],
                    error=dict(message=row.get('error'),error_type=row.get('error_type'),
                               runtime_result=row.get('generation',{}).get('result',{}),
                               partial_output=row.get('partial_output')),
                    prompts=[c.get('conversation_messages',c.get('input_text')) for c in row.get('calls',[])],
                    timing=row.get('timing',{}),mask_metrics=row.get('mask_metrics'),
                    sampling=row.get('sampling',manifest.get('sampling')),
                    mass_comparison_group=config['decoding'],
                    output_latency_seconds=row.get('timing',{}).get('output_latency_seconds'),
                    raw_file=str(path),raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                records[task_id]=result
        configurations[config['id']]=dict(config=config,records=records,
            summary=_summary(list(records.values()),len(spec['tasks'])))
    common=set(spec['tasks'])
    for data in configurations.values():
        common.intersection_update(data['records'])
    matched=[task for task in spec['tasks'] if task in common]
    for data in configurations.values():
        data['matched_summary']=_summary([data['records'][task] for task in matched],len(matched))
    return dict(protocol=spec['protocol'],spec=str(spec_path),spec_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        source_review=str(source_review) if source_review else None,
        source_review_sha256=hashlib.sha256(Path(source_review).read_bytes()).hexdigest() if source_review else None,
        task_order=spec['tasks'],matched_completed_tasks=matched,configurations=configurations,
        interpretation='Development diagnostic; compare only the common completed task intersection. No winner selected. Missing measurements are null, not zero.',
        mass_interpretation='Removed mass is grouped by decoding configuration: sampled uses temperature 0.6 before top-k/top-p; greedy uses raw-logit softmax (temperature 1). Do not interpret cross-decoding mass differences as a causal restrictiveness comparison.')


def render_html(report):
    esc=lambda value:html.escape(str(value))
    cells=[]
    for name,data in report['configurations'].items():
        s=data['summary'];m=data['matched_summary']
        cells.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in
            (name,s['observed'],s['pending'],s['schema'],s['semantic'],s['reviewed_semantic'],m['schema'],m['reviewed_semantic'],m['output_latency_seconds']))+'</tr>')
    details=[]
    for task in report['task_order']:
        details.append('<h2>'+esc(task)+'</h2><table><tr><th>Configuration</th><th>Outcome</th><th>Evidence</th></tr>')
        for name,data in report['configurations'].items():
            row=data['records'].get(task)
            if row is None:
                details.append('<tr><td>'+esc(name)+'</td><td>Pending</td><td></td></tr>');continue
            evidence='<a href="/prompt-mode-report/details/'+detail_filename(name,task)+'">Inspect output, source, errors and prompts</a>'
            details.append('<tr><td>'+esc(name)+'</td><td>'+esc(f"{row['status']}; schema {row['schema']}; frozen semantic {row['semantic']}; reviewed {row['reviewed_semantic']}")+'</td><td>'+evidence+'</td></tr>')
        details.append('</table>')
    return '<!doctype html><meta charset="utf-8"><title>Prompt-mode comparison</title><style>body{font:15px system-ui;margin:24px}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}table{border-collapse:collapse;width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{max-width:900px}</style><h1>Prompt-mode comparison</h1><p>'+esc(report['interpretation'])+'</p><p>Explicit source review: '+esc(report.get('source_review') or 'none')+'; frozen scores retained. Not every new output has been reviewed yet.</p><p>'+esc(report['mass_interpretation'])+'</p><p>Common completed tasks: '+esc(len(report['matched_completed_tasks']))+'</p><table><tr><th>Configuration</th><th>Observed</th><th>Pending</th><th>All observed schema</th><th>Frozen semantic scoring</th><th>With explicit source review</th><th>Matched schema</th><th>Matched reviewed semantics</th><th>Matched latency (seconds)</th></tr>'+''.join(cells)+'</table>'+''.join(details)


def detail_filename(config, task):
    if not all(re.fullmatch(r'[A-Za-z0-9_.-]+', value) for value in (config,task)):
        raise ValueError('Unsafe detail identifier')
    return config+'--'+task+'.html'


def render_detail(config, row):
    esc=lambda value:html.escape(str(value))
    def pretty(value):
        return json.dumps(value,ensure_ascii=False,indent=2)
    def section(title, value, *, text=False, opened=False):
        body=value if text and isinstance(value,str) else pretty(value)
        return '<details'+(' open' if opened else '')+'><summary>'+esc(title)+'</summary><pre>'+esc(body)+'</pre></details>'
    output=row['output']
    try:
        parsed=json.loads(output) if isinstance(output,str) else output
    except (ValueError,TypeError):
        parsed={'parse_error':'Output is not a complete JSON document; inspect exact wire below.'}
    parts=['<!doctype html><meta charset="utf-8"><title>'+esc(row['task'])+'</title>',
           '<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f8;padding:12px}summary{cursor:pointer;padding:8px;font-weight:600}article{border:1px solid #ddd;margin:12px 0;padding:12px}</style>',
           '<a href="/prompt-mode-results">Back to comparison</a><h1>'+esc(row['task'])+'</h1><p>'+esc(config)+'</p>',
           '<p>'+esc(f"{row['status']}; schema {row['schema']}; semantic {row['semantic']}")+'</p>',
           '<p>Raw source SHA-256: <code>'+esc(row['raw_sha256'])+'</code></p>',
           '<p>Input identity: <code>'+esc(row['input_sha256'])+'</code></p>',
           section('Parsed output (display view; exact wire below)',parsed,opened=True),
           section('Exact output wire',output,text=True),'<h2>Original input</h2>']
    original=row['original_input']
    if isinstance(original,dict):
        for key,value in original.items():
            parts.append(section(key,value,text=isinstance(value,str),opened=True))
    else:
        parts.append(section('Original input',original,text=isinstance(original,str),opened=True))
    source=row.get('source')
    if source is not None:
        parts.append(section('Source',source,text=isinstance(source,str)))
    for title,key in [('Schema','schema_document'),('Semantic scoring','automatic_semantic'),
                      ('Frozen exact-output review','adjudication'),('Additional source review','source_review'),('Runtime result/errors','error'),
                      ('Timing','timing'),('Sampling configuration','sampling'),('Aggregate mask measurements','mask_metrics')]:
        parts.append(section(title,row.get(key)))
    parts.append('<h2>Model calls</h2>')
    for index,call in enumerate(row.get('calls',[]),1):
        parts.append('<details><summary>Call '+str(index)+'</summary>')
        messages=call.get('conversation_messages')
        if isinstance(messages,list):
            for n,message in enumerate(messages,1):
                parts.append(section('Message '+str(n)+' — '+message.get('role','unknown'),message.get('content'),text=True))
        else:
            parts.append(section('Input text',call.get('input_text'),text=True))
        parts.append(section('Model answer',call.get('text'),text=True))
        parts.append(section('Mask measurements for this call',call.get('mask_metrics')))
        parts.append('</details>')
    return ''.join(parts)


def write_report(report, destination):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'details').mkdir(exist_ok=True)
    for config,data in report['configurations'].items():
        for task,row in data['records'].items():
            (destination/'details'/detail_filename(config,task)).write_text(render_detail(config,row))
    (destination/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (destination/'index.html').write_text(render_html(report))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--spec',type=Path,default=Path('experiments/specs/prompt_modes/20261129_matrix.json'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--source-review',type=Path,help='Explicit exact-output overlay; frozen scores remain visible')
    args=parser.parse_args()
    report=build_report(args.root,args.spec,source_review=args.source_review)
    # Derived files cannot replace raw inputs.
    if args.out.resolve()==args.root.resolve() or args.out.resolve() in [p.resolve() for p in args.root.glob('*/evaluations')]:
        raise ValueError('Use a separate derived report directory')
    write_report(report,args.out)
    print(json.dumps({'matched':len(report['matched_completed_tasks']),'configs':{k:v['summary'] for k,v in report['configurations'].items()}}))


if __name__=='__main__':main()
