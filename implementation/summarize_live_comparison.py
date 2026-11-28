"""Rescore synced raw reports without modifying the measurements or model prompts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from implementation.semantic_scoring import score
from implementation.tests.check_contract_tasks import MANIFEST,verify


def summarize(path):
    raw=path.read_bytes();report=json.loads(raw);manifest=json.loads(MANIFEST.read_text());verify(manifest)
    tasks={t['id']:t for t in manifest['tasks']}
    rows=[]
    for row in report['results']:
        task=tasks[row['id']]
        if row['schema_sha256']!=task['schema_sha256']:raise ValueError('SCHEMA_HASH_MISMATCH')
        rows.append(dict(id=row['id'],system=row['system'],target=row['target'],
            status=row['result']['status'],code=row['result'].get('code'),schema_valid=row.get('schema_valid'),
            expected_rejection=row.get('expected_rejection'),semantic=score(task,row['result']),
            seconds=row['total_seconds']))
    if len({(r['id'],r['system']) for r in rows})!=len(rows):raise ValueError('DUPLICATE_RESULT')
    summaries={}
    for system in dict.fromkeys(r['system'] for r in rows):
        generation=[r for r in rows if r['system']==system and r['target']=='valid_task_completion']
        failures=[r for r in rows if r['system']==system and r['target']!='valid_task_completion']
        semantics=[r for r in generation if isinstance(r['semantic'],dict)]
        summaries[system]=dict(generation_tasks=len(generation),valid=sum(r['schema_valid'] is True for r in generation),
            invalid=sum(r['schema_valid'] is False for r in generation),no_document=sum(r['schema_valid'] is None for r in generation),
            semantic_passed=sum(r['semantic']['passed'] for r in semantics),semantic_scored=len(semantics),
            expected_rejections=sum(r['expected_rejection'] is True for r in failures) if system.startswith('ours_') else None,
            failure_tasks=len(failures))
    return dict(raw_file=str(path),raw_sha256=hashlib.sha256(raw).hexdigest(),
        rubric_sha256=hashlib.sha256(Path(__file__).with_name('semantic_scoring.py').read_bytes()).hexdigest(),
        model=report['model'],revision=report['revision'],versions=report['versions'],
        note='Development-set tuning, one greedy run; custom partial semantic rubrics, not official benchmark scores. No throughput inference.',
        summaries=summaries,rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('raw',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=summarize(args.raw);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['summaries'],indent=2))
