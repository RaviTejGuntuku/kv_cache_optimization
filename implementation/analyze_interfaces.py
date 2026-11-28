"""Independently validate synced serial hole-interface experiment artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
from implementation.run_semantic_tasks import ROOT,parse_json
from implementation.schema_validation import validator_for
from implementation.semantic_scoring import score


def analyze(raw_path):
    manifest_path=ROOT/'docs/benchmark_contract_tasks/tasks.json'
    raw=parse_json(raw_path.read_text())
    manifest_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if raw['manifest_sha256']!=manifest_hash:raise ValueError('Manifest identity changed')
    tasks={t['id']:t for t in parse_json(manifest_path.read_text())['tasks']}
    rows=[];seen=set()
    for row in raw['results']:
        identity=(row['id'],row['prompt_style'])
        if identity in seen:raise ValueError('Duplicate task/interface result')
        seen.add(identity);task=tasks[row['id']]
        if task['schema_sha256']!=row['schema_sha256']:raise ValueError('Schema identity changed')
        result=row['result']
        valid=validator_for(task['schema']).is_valid(result['value']) if result['status']=='success' else None
        if valid!=row.get('schema_valid'):raise ValueError('Independent schema validation disagrees')
        rows.append(dict(id=row['id'],prompt_style=row['prompt_style'],schema_valid=valid,
                         semantic_score=score(task,result),generated_tokens=row['generated_tokens'],
                         result=result['status'],failure_code=result.get('code'),failure=result.get('message')))
    return dict(scope='Observed development ablation rows only; not held-out performance',
                raw_path=str(raw_path),raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                manifest_sha256=manifest_hash,reasoning=raw['reasoning'],
                completion_policy=raw.get('completion_policy','source_grounded'),
                group_records=raw.get('group_records',False),
                max_generated_tokens=raw['max_generated_tokens'],results=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=analyze(args.raw)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('Revalidated',len(report['results']),'synced interface rows')
