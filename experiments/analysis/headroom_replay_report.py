"""Independent, provenance-checked scoring of immutable headroom replay attempts."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from implementation.run_semantic_tasks import exact_json,parse_json
from implementation.schema_validation import validator_for

OUTCOMES=['valid','invalid','incomplete','rejection','error','pending']


def compiler_coverage(root):
    """Separate CPU audit; never substitute these rows for GPU measurements."""
    runs = {}
    latest = 'headroom-release' if (Path(root) / 'headroom-release/summary.json').exists() else 'headroom-final'
    for label, directory in [('before', 'headroom-before'), ('current', latest)]:
        path = Path(root) / directory
        metadata = json.loads((path / 'metadata.json').read_text()) if (path / 'metadata.json').exists() else {}
        summary = json.loads((path / 'summary.json').read_text()) if (path / 'summary.json').exists() else None
        source = path / 'results.jsonl'
        records = {}
        lines = source.read_text().splitlines() if source.exists() else []
        for index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1 and summary is None:
                    break  # An in-progress append is not a compiler outcome.
                raise
            if record['id'] in records:
                raise ValueError('Duplicate CPU audit task: ' + record['id'])
            records[record['id']] = record
        runs[label] = dict(metadata=metadata, summary=summary, records=records,
            source=str(source), updated_at=datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat() if source.exists() else None)
    before, current = runs['before'], runs['current']
    for key in ['manifest_sha256', 'max_output_bytes', 'numeric_profile', 'max_recursive_calls']:
        if before['metadata'].get(key) != current['metadata'].get(key) and current['metadata']:
            raise ValueError('CPU audits use different ' + key)
    rows = []
    for task, old in before['records'].items():
        new = current['records'].get(task)
        if new and old['schema_sha256'] != new['schema_sha256']:
            raise ValueError('CPU audit schema mismatch: ' + task)
        rows.append(dict(task_id=task, schema_sha256=old['schema_sha256'], before=old, current=new))
    for run in runs.values():
        run['observed'] = len(run['records'])
        run['compiled'] = sum(record['result'].get('status') == 'compiled' for record in run.pop('records').values())
    return dict(scope='CPU compilation only. Acceptance is not a new GPU validity or timing result; historical GPU attempts remain unchanged.',
        expected=len(rows), complete=current['summary'] is not None and current['observed'] == len(rows),
        before=before, current=current, rows=rows)


def strip_one_fence(text):
    """Tolerate one enclosing block, never extract JSON from surrounding prose."""
    lines=text.strip().splitlines(keepends=True)
    if len(lines)<2:return text
    opening=re.fullmatch(r'(`{3,}|~{3,})[^`~\r\n]*',lines[0].strip())
    if not opening:return text
    fence=opening[1]
    if not re.fullmatch(re.escape(fence[0])+'{'+str(len(fence))+',}',lines[-1].strip()):return text
    return ''.join(lines[1:-1])


def score_wire(wire,schema):
    normalized=strip_one_fence(wire)
    try:value=parse_json(normalized)
    except (ValueError,TypeError) as error:
        return dict(outcome='invalid',failure_kind='json_malformed',reason='Invalid JSON: '+str(error),fence_removed=normalized!=wire,
                    validation_errors=[dict(kind='json_parse',message=str(error))])
    try:errors=list(validator_for(schema).iter_errors(value))
    except Exception as error:
        return dict(outcome='error',failure_kind='validator_error',reason='Independent validator failed: '+str(error),
                    fence_removed=normalized!=wire,validation_errors=[])
    return dict(outcome='invalid' if errors else 'valid',failure_kind='schema_invalid' if errors else 'valid',value=value,fence_removed=normalized!=wire,
                reason=', '.join(sorted({str(e.validator) for e in errors})),
                validation_errors=[dict(kind='schema',keyword=e.validator,path=list(e.absolute_path),
                    schema_path=list(e.absolute_schema_path),message=e.message) for e in errors])

SYSTEMS=['unconstrained','xgrammar','xgrammar_any_order','llguidance','ours']


def matched_comparison(rows):
    groups={}
    for row in rows:groups.setdefault((row['model'],row['task_id']),{})[row['system']]=row
    complete=[group for group in groups.values()
              if all(system in group and group[system]['finalized'] for system in SYSTEMS)]
    summaries=[]
    for system in SYSTEMS:
        subset=[group[system] for group in complete]
        counts=Counter(row['outcome'] for row in subset)
        summaries.append(dict(system=system,expected=len(complete),
            **{outcome:counts[outcome] for outcome in OUTCOMES},
            failure_breakdown=dict(Counter(row['failure_kind'] for row in subset))))
    return dict(groups=len(complete),total_groups=len(groups),summary=summaries,
                scope='Only model–schema cases with final records for all five methods. Rejections and failures remain in the denominator.')


def attach_continuation_cohorts(report, root):
    directory = Path(root) / 'continuation-20261127'
    manifest_path = directory / 'pending-manifest.json'
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    if manifest['hashes']['manifest_sha256'] != report['manifest_sha256']:
        raise ValueError('Continuation manifest identity mismatch')
    inventory = json.loads((directory / 'baseline-artifact-hashes.json').read_text())
    for artifact in inventory['artifacts']:
        if hashlib.sha256((Path(root) / artifact['path']).read_bytes()).hexdigest() != artifact['sha256']:
            raise ValueError('Protected replay artifact changed: ' + artifact['path'])
    identities = {}
    for cohort, cells in [('original', manifest['protected_cells']), ('continuation', manifest['pending_cells'])]:
        for cell in cells:
            key = cell['model'], cell['task_id'], cell['system']
            if key in identities:
                raise ValueError('Duplicate continuation assignment')
            identities[key] = cohort, cell['attempt_id']
    for row in report['rows']:
        cohort, attempt = identities[(row['model'], row['task_id'], row['system'])]
        if row.get('attempt_id') and row['attempt_id'] != attempt:
            raise ValueError('Continuation attempt identity mismatch')
        row['cohort'] = cohort
    summaries = []
    for cohort in ['original', 'continuation']:
        rows = [row for row in report['rows'] if row['cohort'] == cohort]
        summaries.append(dict(id=cohort, expected=len(rows), finalized=sum(row['finalized'] for row in rows),
            matched=matched_comparison(rows),
            outcome_counts=dict(Counter(row['outcome'] for row in rows))))
    report['cohorts'] = dict(scope='Original protected attempts and never-started continuation cells use separate compiler checkpoints. Pooled counts do not describe a single compiler version. Each cohort comparison includes only cases completed by all five methods inside that cohort.',
        pending_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        protected_artifacts_verified=len(inventory['artifacts']), summaries=summaries)


def schema_digest(value):
    # Match the frozen task-manifest digest convention, not wire serialization.
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()



def failure_kind(status,reason):
    if status=='validator_error':return 'validator_error'
    evidence=reason.lower()
    if 'deadline' in evidence or 'timeout' in evidence or 'timed out' in evidence:return 'deadline'
    if status=='unsupported_schema':return 'compile_rejection'
    if status=='context_limit':return 'context_limit'
    if status=='reasoning_incomplete':return 'reasoning_incomplete'
    if status=='incomplete':
        return 'final_token_incomplete' if 'token' in evidence else 'final_incomplete'
    if status in (None,'pending','running'):return 'pending'
    return 'runtime_error'

def analyze(manifest_bytes,snapshot_bytes,models,attempt_files,started_files=(),run_files=()):
    manifest=parse_json(manifest_bytes.decode());hash_manifest=json.loads(manifest_bytes)
    manifest_hash=hashlib.sha256(manifest_bytes).hexdigest()
    snapshot_hash=hashlib.sha256(snapshot_bytes).hexdigest()
    tasks={}
    for task,hash_task in zip(manifest['tasks'],hash_manifest['tasks']):
        if task['id'] in tasks:raise ValueError('Duplicate manifest task')
        if task['schema_sha256']!=schema_digest(hash_task['schema']):raise ValueError('Manifest schema hash mismatch')
        tasks[task['id']]=task
    registry={model['id']:model['revision'] for model in models}
    if len(registry)!=len(models):raise ValueError('Duplicate expected model')
    def load_records(files):
        records={}
        for path,content in files:
            record=parse_json(content.decode())
            identity=record['task_id'],record['model'],record['system']
            if identity[0] not in tasks or identity[1] not in registry or identity[2] not in SYSTEMS:
                raise ValueError('Unknown attempt identity: '+str(identity))
            if record.get('revision')!=registry[identity[1]]:raise ValueError('Model revision mismatch')
            if record.get('phase')!='primary' or record.get('seed')!=0:raise ValueError('Unexpected phase or seed')
            for key,expected in [('manifest_sha256',manifest_hash),('frozen_snapshot_sha256',snapshot_hash),
                                 ('schema_sha256',tasks[identity[0]]['schema_sha256'])]:
                if record.get(key)!=expected:raise ValueError(key+' mismatch')
            if identity in records:raise ValueError('Duplicate immutable attempt identity')
            if 'effective_schema' in record:
                plain=json.loads(content)['effective_schema']
                if schema_digest(plain)!=tasks[identity[0]]['schema_sha256']:
                    raise ValueError('Recorded effective schema differs from manifest')
            records[identity]=(record,dict(path=str(path),sha256=hashlib.sha256(content).hexdigest()))
        return records
    runs=[]
    for path,content in run_files:
        run=parse_json(content.decode())
        if run.get('model') not in registry or run.get('revision')!=registry[run['model']]:
            raise ValueError('Run model revision mismatch')
        if run.get('manifest_sha256')!=manifest_hash or run.get('frozen_snapshot_sha256')!=snapshot_hash:
            raise ValueError('Run input identity mismatch')
        runs.append(dict(artifact=dict(path=str(path),sha256=hashlib.sha256(content).hexdigest()),
            metadata={key:value for key,value in run.items() if key!='planned_cells'},
            planned_cells=len(run.get('planned_cells',[]))))
    attempts=load_records(attempt_files);started=load_records(started_files)
    rows=[]
    for model in models:
        for task in tasks.values():
            for system in SYSTEMS:
                identity=task['id'],model['id'],system
                row=dict(task_id=task['id'],model=model['id'],revision=model['revision'],system=system,
                    schema_sha256=task['schema_sha256'],outcome='pending',failure_kind='pending',finalized=False,seconds=None,
                    progress_state='not_started',reason='No started marker or immutable final attempt published',validation_errors=[],provenance={})
                if identity in started:
                    marker,artifact=started[identity]
                    row.update(started=True,attempt_id=marker.get('attempt_id'),started_artifact=artifact,started_at=marker.get('started_at'),
                        progress_state='started_without_final',
                        reason='Started marker exists; no final measurement yet')
                if identity in attempts:
                    record,artifact=attempts[identity]
                    status=record.get('status');timings=record.get('timings') or {}
                    row.update(finalized=status not in (None,'pending','running'),original_status=status,
                        progress_state='finalized' if status not in (None,'pending','running') else 'started_without_final',
                        attempt_id=record.get('attempt_id'),artifact=artifact,
                        seconds=timings.get('T_request'),timings=timings,
                        reason=str(record.get('stop_reason') or record.get('reason') or record.get('message') or record.get('error') or (exact_json(record['errors']) if record.get('errors') else status)),
                        active_phase=record.get('active_phase'),budgets=record.get('budgets'),
                        work=record.get('work'),compiler_warnings=record.get('compiler_warnings'),
                        compiler_result=record.get('our_compile_result'),runtime_result=record.get('our_result'),
                        generated_tokens=record.get('generated_tokens'),
                        reasoning_tokens=record.get('reasoning_tokens'),final_tokens=record.get('final_tokens'),
                        document_tokens=record.get('document_tokens'),document_bytes=record.get('document_bytes'))
                    row['failure_kind']=failure_kind(status,row['reason'])
                    row['provenance']={key:record[key] for key in (
                        'manifest_sha256','frozen_snapshot_sha256','versions','device','gpu','node',
                        'effective_generation_config','generation_limits','source_sha256','binary_sha256',
                        'compiler_sha256','runtime_sha256','mask_server_sha256','tokenizer_sha256',
                        'normalization_version','prompt','backend_prompt','provenance','frozen_session_sha256',
                        'original_schema_sha256','backend_schema_sha256','dialect_overrides','backend_dialect_overrides',
                        'code_sha256','vocabulary_sha256','run_metadata') if key in record}
                    if status=='success':
                        wire=record.get('output')
                        if not isinstance(wire,str):raise ValueError('Successful attempt lacks raw output text')
                        row.update(output=wire,**score_wire(wire,task['schema']))
                        if record.get('schema_valid') is not None and row['outcome'] in ('valid','invalid'):
                            row['raw_validation_disagrees']=record['schema_valid']!=(row['outcome']=='valid')
                    elif row['failure_kind']=='deadline':row['outcome']='incomplete'
                    elif status=='unsupported_schema':row['outcome']='rejection'
                    elif status in ('incomplete','reasoning_incomplete','context_limit'):row['outcome']='incomplete'
                    elif status in (None,'pending','running'):row['outcome']='pending'
                    else:row['outcome']='error'
                    if row['outcome']!='valid' and record.get('errors'):row['original_errors']=record['errors']
                    if status!='success' and (record.get('partial_output') or record.get('output')):
                        row['partial_wire']=record.get('partial_output') or record['output']
                rows.append(row)
    summary=[]
    for model in models:
        for system in SYSTEMS:
            subset=[r for r in rows if r['model']==model['id'] and r['system']==system]
            counts=Counter(r['outcome'] for r in subset)
            summary.append(dict(model=model['id'],revision=model['revision'],system=system,expected=len(tasks),
                finalized=sum(r['finalized'] for r in subset),failure_breakdown=dict(Counter(r['failure_kind'] for r in subset)),**{outcome:counts[outcome] for outcome in OUTCOMES}))
    finalized=sum(r['finalized'] for r in rows)
    return dict(version='headroom-replay-report-v1',manifest_sha256=manifest_hash,
        frozen_snapshot_sha256=snapshot_hash,models=models,systems=SYSTEMS,expected_rows=len(rows),
        observed_attempts=len(attempts),started_markers=len(started),finalized_rows=finalized,
        complete=finalized==len(rows),summary=summary,rows=rows,runs=runs,
        progress_counts=dict(Counter(row['progress_state'] for row in rows)),
        matched=matched_comparison(rows),
        scoring=dict(oracle='implementation.schema_validation.validator_for',
            oracle_sha256=hashlib.sha256((Path(__file__).resolve().parents[2]/'implementation/schema_validation.py').read_bytes()).hexdigest(),
            jsonschema_version=version('jsonschema'),dialect='effective JSON Schema Draft 2020-12 manifest',formats='annotation only; assertions disabled',
            json='Strict JSON with duplicate keys and nonfinite numbers rejected',
            fences='One enclosing backtick or tilde code block tolerated; no prose extraction or repair'),
        scope='Selected original headroom schemas reinterpreted under the frozen effective 2020-12 manifest. '
            'Independent schema validity is not semantic quality. Missing or started-only attempts remain pending, '
            'not failures. Final budget/context exhaustion is incomplete. Error/rejection time is not a valid-document speedup.')


def markdown(report):
    lines=['# Original headroom replay: independent conformance report','',
        f"**{'COMPLETE' if report['complete'] else 'PARTIAL'}:** {report['finalized_rows']}/{report['expected_rows']} final attempts.",'',
        report['scope'],'',
        'One enclosing Markdown fence is tolerated; duplicate object keys and nonfinite numbers are rejected. Format assertions are disabled. Rows preserve request/final/reasoning/setup timing, token budgets, pinned model revisions, and source/artifact identities.','',
        '| Model | Method | Valid | Invalid | Incomplete | Rejection | Error | Pending | Expected |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in report['summary']:
        lines.append('| '+row['model']+' | '+row['system']+' | '+' | '.join(str(row[k]) for k in OUTCOMES+['expected'])+' |')
    lines+=['','## Same completed cases across all five methods','',report['matched']['scope'],'',
        '| Method | Valid | Invalid | Incomplete | Rejected | Error | Cases |','|---|---:|---:|---:|---:|---:|---:|']
    for row in report['matched']['summary']:
        lines.append('| '+row['system']+' | '+' | '.join(str(row[k]) for k in ['valid','invalid','incomplete','rejection','error','expected'])+' |')
    if report.get('cohorts'):
        lines+=['', '## Compiler checkpoint cohorts', '', report['cohorts']['scope'], '',
                '| Cohort | Method | Valid | Invalid | Incomplete | Rejected | Error | Matched cases |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for cohort in report['cohorts']['summaries']:
            for row in cohort['matched']['summary']:
                lines.append('| '+cohort['id']+' | '+row['system']+' | '+' | '.join(str(row[k]) for k in ['valid','invalid','incomplete','rejection','error','expected'])+' |')
    lines+=['','## Explicit outcome breakdown','', '| Model | Method | Outcome categories |','|---|---|---|']
    for row in report['summary']:
        lines.append('| '+row['model']+' | '+row['system']+' | '+', '.join(f'{key}: {count}' for key,count in sorted(row['failure_breakdown'].items()))+' |')
    lines+=['','## Per-task outcomes and time to outcome','',
        'These are times to the recorded outcome, not comparative speedups. Pending rows have no completed-request measurement.','',
        '| Model | Task | Method | Outcome | Request seconds | Final seconds | Reason |',
        '|---|---|---|---|---:|---:|---|']
    def escape(value):return str(value).replace('|','\\|').replace('\n',' ')
    def seconds(value):return '—' if value is None else f'{value:.3f}'
    for row in report['rows']:
        lines.append('| '+' | '.join([row['model'],row['task_id'],row['system'],row['failure_kind'],seconds(row['seconds']),
            seconds(row.get('timings',{}).get('T_final')),escape(row['reason'])[:200]])+' |')
    lines+=['',f"Manifest SHA-256: `{report['manifest_sha256']}`",f"Frozen snapshot SHA-256: `{report['frozen_snapshot_sha256']}`",'',
        'The JSON report retains exact outputs, complete validation errors, individual artifact hashes and per-attempt protocol metadata. No historical scores are inherited.','']
    return '\n'.join(lines)


def main():
    from implementation.headroom_replay import MODEL_REGISTRY,SNAPSHOT_SHA256
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if hashlib.sha256(args.snapshot.read_bytes()).hexdigest()!=SNAPSHOT_SHA256:
        raise ValueError('Frozen original snapshot identity changed')
    models=[dict(id=name,revision=revision) for name,revision in MODEL_REGISTRY]
    files=lambda folder:[(str(p),p.read_bytes()) for p in sorted((args.root/folder).glob('*.json'))]
    report=analyze(args.manifest.read_bytes(),args.snapshot.read_bytes(),models,files('attempts'),files('started'),
        [(str(p),p.read_bytes()) for p in sorted((args.root/'runs').glob('*/*.json'))])
    report.update(manifest_path=str(args.manifest),frozen_snapshot_path=str(args.snapshot),
        raw_root=str(args.root),reporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        generated_at=datetime.now(timezone.utc).isoformat(),
        last_artifact_at=datetime.fromtimestamp(max((p.stat().st_mtime for folder in ['attempts','started']
            for p in (args.root/folder).glob('*.json')),default=0),timezone.utc).isoformat())
    status_path=args.root/'run-status.json'
    report['session_status']=json.loads(status_path.read_text()) if status_path.exists() else dict(state='unknown',reason='No session status checkpoint supplied')
    status=report['session_status']
    for row in report['rows']:
        if not row['finalized'] and row.get('attempt_id') in status.get('interrupted_attempt_ids',[]):
            row['reason']=status['interrupted_reason']
            row['interruption_kind']='validator_error'
    post_path=args.root/'post-fix/verification.json'
    report['post_fix']=json.loads(post_path.read_text()) if post_path.exists() else None
    attach_continuation_cohorts(report,args.root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(exact_json(report)+'\n');args.output.with_suffix('.md').write_text(markdown(report))
    print(f"{report['finalized_rows']}/{report['expected_rows']} finalized; complete={report['complete']}")


if __name__=='__main__':main()
