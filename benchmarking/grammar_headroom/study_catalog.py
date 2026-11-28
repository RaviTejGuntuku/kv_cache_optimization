"""Read-only catalog of the five structured-output studies, with run provenance."""
import json
from pathlib import Path
from urllib.parse import quote, urlencode

RUNS = {
 '20261020T034017Z__schema_json_study': 'Original schema/eviction study',
 '20261020T113139Z__schema_json_full_retry': 'Original full-context timeout retries',
 '20261102T172210Z__schema_json_followup': 'Open-model compression study',
 '20261102T205832Z__schema_json_api': 'GPT and Claude — 400 tasks each',
 '20261103T143338Z__full_context_400': 'Latest full-context run — partial coverage',
}


def catalog_runs(base):
    runs = dict(RUNS)
    candidates=[*Path(base).glob('*__schema_stress_*'),*Path(base).glob('*__structured_generation_headroom_*')]
    for root in sorted(candidates):
        manifest = root/'run_manifest.json'
        published = root/'analysis/latest.json'
        validated = root/'analysis/validation.json'
        if not (manifest.exists() and published.exists() and validated.exists()):
            continue
        data = json.loads(manifest.read_text())
        if data.get('experiment') == 'structured_generation_headroom' and json.loads(validated.read_text()).get('passed') is True:
            count=len({c['task_id'] for c in data['planned_cells']})
            models=len({c['model'] for c in data['planned_cells']})
            stage='integration smoke' if data.get('purpose')=='integration_smoke' else data['phase']
            runs[root.name]=f"Structured generation · {data.get('platform','unknown')} · {count} schemas · {models} models · {stage} · {root.name.split('__')[0]}"
        elif data.get('experiment') == 'schema_stress' and json.loads(validated.read_text()).get('passed') is True:
            method='required-field template' if data.get('structure_policy') else 'prototype filler'
            count=len({c['task']['task_id'] for c in data['planned_cells']})
            runs[root.name] = f"Schema stress · {data.get('platform','unknown')} · {count} schemas · {method} · {data['phase']} · {root.name.split('__')[0]}"
    return runs


def load_catalog(base):
    rows=[];catalog=[]
    for run_id,label in catalog_runs(base).items():
        root=Path(base)/run_id
        measured='__schema_stress_' in run_id or '__structured_generation_headroom_' in run_id
        published = root/'analysis/latest.json' if (root/'run_manifest.json').exists() and measured else root/'latest.json'
        if published.exists():
            data=json.loads(published.read_text())['rows']
            score_path=root/'fence-stripped-analysis.json'
            scores={x['attempt_id']:x for x in json.loads(score_path.read_text())['rows']} if score_path.exists() else {}
            for record in data:
                row=dict(record,**{k:v for k,v in scores.get(record['attempt_id'],{}).items() if k!='attempt_id'})
                if measured:
                    row['calls']=[]
                    row['decisions']=[{k:v for k,v in decision.items() if k!='schema'} for decision in record.get('decisions',[])]
                    row['details_url']='/study-details?'+urlencode(dict(study=run_id,attempt=record['attempt_id']))
                    record.pop('calls',None)
                    record.pop('decisions',None)
                row.update(study_id=run_id,study_label=label,source_attempt=record['attempt_id'])
                rows.append(row)
        else:
            path=root/'core/analysis/latest.json'
            if not path.exists():continue
            for task in json.loads(path.read_text())['tasks']:
                for record in task['runs']:
                    complete=record['finish_reason']=='eos';scores=record['scores']
                    rows.append(dict(study_id=run_id,study_label=label,source_attempt=record['run_id'],attempt_id=record['run_id'],
                        legacy=True,phase='main',selected_latest=True,reused_from=record.get('reused_from'),
                        condition=dict(model={'id':task['model']},task_id=task.get('source_task_id',task['task_id']),policy=record['policy'],retention=None,
                            context_label='capacity '+str(record['capacity'])+' tokens',constraint_engine='none',output_mode='structured',prompt=task['input'],schema=task['schema']),
                        benchmark=task['benchmark'],completion='complete' if complete else record['finish_reason'],output=record['output'],
                        json_syntax_ok=scores.get('json_validity') if complete else None,schema_ok=scores.get('schema_compliance') if complete else None,
                        bfcl_task_ok=None,success=complete and scores.get('schema_compliance') is True,
                        errors=[record['diagnostic']],legacy_url='http://127.0.0.1:'+('8768' if 'retry' in run_id else '8766')+'/',
                        trace_url=record.get('trace_url'),score_note='Original archived scoring; no fence-normalized reanalysis'))
        entry=dict(id=run_id,label=label,attempts=sum(x['study_id']==run_id for x in rows))
        if measured and (root/'analysis/validation.json').exists():
            own=[x for x in rows if x['study_id']==run_id]
            manifest=json.loads((root/'run_manifest.json').read_text())
            primary=[x for x in own if x['phase'] not in ['warm']]
            entry.update(experiment=manifest['experiment'],phase=manifest['phase'],purpose=manifest.get('purpose'),planned=len(primary),
                         valid=sum(x['status']=='valid' for x in primary),
                         statuses={status:sum(x['status']==status for x in primary) for status in sorted({x['status'] for x in primary})},
                         artifact_base='/study-artifact?study='+quote(run_id,safe='')+'&file=')
            if manifest['experiment']=='structured_generation_headroom' and (root/'analysis/hardware_timing.png').is_file():
                entry['hardware_report']=True
            if manifest['experiment']=='structured_generation_headroom' and all((root/'analysis'/name).is_file()
                    for name in ['schema_latency.png','schema_timing_primary.png','schema_timing_warm.png']):
                entry['schema_timing_report']=True
            if manifest.get('purpose')=='integration_smoke':
                entry['phase']='pilot'
        catalog.append(entry)
    return dict(rows=rows,studies=catalog)


def read_study_details(base,study,attempt):
    if study not in catalog_runs(base) or not ('__schema_stress_' in study or '__structured_generation_headroom_' in study) or len(attempt)!=24 or any(c not in '0123456789abcdef' for c in attempt):
        raise ValueError('Unknown study or invalid attempt')
    record=json.loads((Path(base)/study/'raw'/attempt/'final.json').read_text())
    result=dict(calls=[{k:v for k,v in call.items() if k!='input_ids'} for call in record['calls']],
                decisions=record['decisions'], backend_schema=record.get('normalized_schema'))
    snapshot=Path(base)/study/'input_snapshot.json'
    if record.get('system')=='lmql' and snapshot.exists():
        sources=json.loads(snapshot.read_text()).get('implementation',{})
        result['helper_sources']={name:text for name,text in sources.items() if name.startswith('manual_lmql')}
    return result
