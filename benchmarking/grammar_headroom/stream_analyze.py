"""Mac-side incremental outcomes; independent of expensive parser playback."""
import argparse
import json
from pathlib import Path
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.bfcl_adapter import load_checker, evaluate
from benchmarking.grammar_headroom.journal import Journal, atomic_json


def score(record, task, checker, language):
    complete=record['completion']=='complete'
    relaxed=record['condition'].get('output_mode')=='relaxed'
    syntax=schema=semantic=None
    errors=[]
    text=record.get('output','')
    if complete and not relaxed:
        try:
            def reject_constant(value):raise ValueError('Non-JSON constant '+value)
            value=json.loads(text,parse_constant=reject_constant)
            syntax=True
        except (ValueError,json.JSONDecodeError) as error:
            syntax=False;schema=False
            errors.append(dict(kind='json_syntax',message=str(error),offset=getattr(error,'pos',None)))
        if syntax:
            original=task.get('verification_schema',task['schema'])
            failures=list(validator_for(original)(original).iter_errors(value))
            schema=not failures
            errors.extend(dict(kind='schema',message=e.message,instance_path=list(e.absolute_path),
                               schema_path=list(e.absolute_schema_path)) for e in failures)
    if complete and task['benchmark']=='BFCL':
        checked=evaluate(checker,language,task,text,relaxed)
        semantic=checked['valid']
        if not semantic:errors.append(dict(kind='bfcl',detail=checked))
    success=complete and (relaxed or schema is True) and (task['benchmark']!='BFCL' or semantic is True)
    return dict(json_syntax_ok=syntax,schema_ok=schema,bfcl_task_ok=semantic,success=success,errors=errors)


def analyze(root,tasks,bfcl):
    checker,language=load_checker(bfcl)
    rows=[]
    for directory in sorted(Path(root).glob('*/attempts')):
        for record in Journal(directory).records():
            task=tasks[record['condition']['task_id']]
            row=dict(record,**score(record,task,checker,language))
            row.update(benchmark=task['benchmark'],prompt=task['prompt'],phase='api' if record['condition'].get('provider') else ('pilot' if directory.parent.name.startswith('pilot_') else 'main'))
            # Full output is retained once; raw token deltas stay in attempt files.
            row.pop('output_ids',None)
            rows.append(row)
    by_attempt={row['attempt_id']:row for row in rows}
    by_condition={}
    for row in rows:
        original=row;seen=set()
        while original.get('retry_of') in by_attempt:
            if original['attempt_id'] in seen:raise ValueError('Cyclic retry provenance')
            seen.add(original['attempt_id'])
            original=by_attempt[original['retry_of']]
        row['logical_condition_id']=original['condition_id']
        by_condition.setdefault(row['logical_condition_id'],[]).append(row)
    for attempts in by_condition.values():
        attempts.sort(key=lambda r:r['finished_at'])
        for row in attempts:
            row['selected_original']=row is attempts[0]
            row['selected_latest']=row is attempts[-1]
    import time
    return dict(updated_at=time.time(),rows=rows,finalized_attempts=len(rows),
                finalized_conditions=len(by_condition),
                original_successes=sum(r['success'] and r['selected_original'] for r in rows),
                latest_successes=sum(r['success'] and r['selected_latest'] for r in rows))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--tasks',type=Path,required=True);ap.add_argument('--bfcl',type=Path,required=True)
    a=ap.parse_args();tasks={t['task_id']:t for t in json.loads(a.tasks.read_text())['tasks']}
    atomic_json(a.root/'latest.json',analyze(a.root,tasks,a.bfcl))
