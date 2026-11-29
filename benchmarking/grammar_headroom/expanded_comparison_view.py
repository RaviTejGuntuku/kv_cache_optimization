"""Read-only inspection of the expanded development manifest; no inferred scores."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from implementation.run_semantic_tasks import exact_json

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'experiments/specs/expanded_comparison/tasks.json'
REPORT=ROOT/'experiments/results/20261126_expanded_gpu/comparison-summary.json'



def pretty(value,depth=0):
    if isinstance(value,(dict,list)) and value:
        indent='  '*(depth+1)
        if isinstance(value,dict):
            parts=[exact_json(k)+': '+pretty(v,depth+1) for k,v in value.items()]
            opening,closing='{','}'
        else:
            parts=[pretty(v,depth+1) for v in value];opening,closing='[',']'
        return opening+'\n'+indent+(',\n'+indent).join(parts)+'\n'+'  '*depth+closing
    return exact_json(value)

def manifest(path=MANIFEST):
    return json.loads(Path(path).read_text(),parse_float=Decimal)


def title(task):
    return task.get('focus') or task.get('name') or task.get('upstream_id') or task['id']



def measured_results(path,report_path=REPORT):
    if not Path(report_path).exists():return None,None
    try:
        report=json.loads(Path(report_path).read_text(),parse_float=Decimal)
        if report['manifest_sha256']!=hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise ValueError('Result manifest hash differs from the inspected manifest')
        schemas={t['id']:t.get('schema_sha256') for t in manifest(path)['tasks']}
        seen=set()
        for row in report['rows']:
            identity=(row['id'],row['system'],row.get('repetition',0))
            if identity in seen or row['id'] not in schemas or row['system'] not in report['systems']:
                raise ValueError('Unknown or duplicate result identity')
            if not schemas[row['id']] or row.get('schema_sha256')!=schemas[row['id']]:
                raise ValueError('Result schema hash differs from the inspected task')
            seen.add(identity)
        return report,None
    except (ValueError,KeyError,TypeError,OSError) as error:
        return None,'Results withheld: '+str(error)


def result_metadata(report):
    if report is None:return None
    return {key:report[key] for key in ('manifest_sha256','raw_sha256','complete','expected_rows',
        'observed_rows','completed_rows','systems','summary','metadata','run_metadata') if key in report}


def task_results(report,task_id,include_output=False):
    if report is None:return []
    rows=[]
    for row in report['rows']:
        if row['id']!=task_id:continue
        item={key:row.get(key) for key in ('system','repetition','outcome','seconds','reason','failure_kind')}
        if include_output:
            item['output_text']=pretty(row['value']) if 'value' in row and row['outcome'] in ('valid','invalid') else row.get('partial_wire') or '(No completed document recorded)'
            item['diagnostics_text']=pretty({key:value for key,value in row.items() if key not in ('value','partial_wire')})
        rows.append(item)
    return rows


def request_preview(task):
    text=' '.join(task.get('input',{}).get('prompt_or_description','').split())
    return text if len(text)<=240 else text[:239].rstrip()+'…'

def overview(path=MANIFEST,report_path=REPORT):
    data=manifest(path)
    report,result_error=measured_results(path,report_path)
    tasks=[dict(id=t['id'],title=title(t),benchmark=t.get('benchmark','Unspecified'),
        target=t['target_outcome'],schema_origin=t.get('schema_origin','unspecified'),
        task_origin=t.get('task_origin','unspecified'),schema_sha256=t.get('schema_sha256'),
        selection_reason=t.get('selection_reason',t.get('rationale','')),
        request_preview=request_preview(t),request_text=t.get('input',{}).get('prompt_or_description',''),
        status='Pending expanded evaluation',results=task_results(report,t['id'])) for t in data['tasks']]
    return dict(scope=data.get('scope','Expanded development comparison'),
        manifest_path=str(Path(path).relative_to(ROOT)) if Path(path).is_relative_to(ROOT) else str(path),
        manifest_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        count=len(tasks),benchmarks=dict(Counter(t['benchmark'] for t in tasks)),
        targets=dict(Counter(t['target'] for t in tasks)),tasks=tasks,
        measured=result_metadata(report),measurement_metadata_text=pretty(result_metadata(report)),result_error=result_error,
        note='Only hash-matched expanded-run results appear. Missing and incomplete rows are not passes. Earlier 15-task results do not count as measurements of this expanded run.')


def detail(task_id,path=MANIFEST,report_path=REPORT):
    data=manifest(path)
    report,result_error=measured_results(path,report_path)
    task=next((t for t in data['tasks'] if t['id']==task_id),None)
    if task is None:raise ValueError('Unknown expanded task')
    # Display exact server-rendered JSON: browser number parsing must not round
    # decimal constraints or large integer reference values in the inspection UI.
    provenance={k:v for k,v in task.items() if k not in {'schema','input','reference','probes'}}
    request=task.get('input',{})
    return dict(id=task['id'],title=title(task),target=task['target_outcome'],
        prompt=request.get('prompt_or_description',''),input_text=pretty(request),
        schema_text=pretty(task['schema']),
        reference_text=pretty(task['reference']) if 'reference' in task else 'No reference fixture supplied.',
        probes_text=pretty(task.get('probes',[])),provenance_text=pretty(provenance),
        schema_sha256=task.get('schema_sha256'),status='Pending expanded evaluation',
        results=task_results(report,task_id,include_output=True),result_error=result_error)
