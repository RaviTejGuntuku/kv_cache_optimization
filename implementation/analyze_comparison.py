"""Independently revalidate synced comparison outputs and apply explicit rubrics."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from implementation.schema_validation import validator_for
from implementation.semantic_scoring import score


def analyze(raw_path, manifest_path):
    raw=json.loads(raw_path.read_text(),parse_float=Decimal)
    manifest=json.loads(manifest_path.read_text(),parse_float=Decimal)
    manifest_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if raw.get('manifest_sha256',manifest_hash)!=manifest_hash:
        raise ValueError('Manifest identity changed')
    tasks={task['id']:task for task in manifest['tasks']}
    rows=[];seen=set()
    for result in raw['results']:
        identity=(result['id'],result['system'])
        if identity in seen:raise ValueError('Duplicate task/system result')
        seen.add(identity)
        task=tasks[result['id']]
        if result['schema_sha256']!=task['schema_sha256']:
            raise ValueError('Schema identity changed')
        validator=validator_for(task['schema'])
        success=result['result']['status']=='success'
        valid=validator.is_valid(result['result']['value']) if success else None
        if success and valid!=result['schema_valid']:
            raise ValueError('Independent validation disagrees with raw result')
        row=dict(id=result['id'],system=result['system'],schema_valid=valid,
                 semantic_score=score(task,result['result']),
                 generated_tokens=result.get('generated_tokens',result.get('metadata',{}).get('output_tokens')),
                 result=result['result']['status'],failure_code=result['result'].get('code'),
                 failure=result['result'].get('message'))
        if 'partial_wire' in result:
            try:
                partial=json.loads(result['partial_wire'],parse_float=Decimal)
                row.update(partial_json_parseable=True,partial_schema_valid=validator.is_valid(partial))
            except ValueError:row['partial_json_parseable']=False
        rows.append(row)
    observed_tasks=sorted({identity[0] for identity in seen})
    observed_systems=sorted({identity[1] for identity in seen})
    missing=[dict(id=task,system=system) for task in observed_tasks for system in observed_systems
             if (task,system) not in seen]
    # Use the manifest denominator, so a partial run cannot look like full coverage.
    generation={identity for identity,task in tasks.items()
                if task.get('target_outcome','valid_task_completion')=='valid_task_completion'}
    rejections=set(tasks)-generation
    conformance={}
    for system in observed_systems:
        measured={row['id']:row for row in rows if row['system']==system}
        completed=[measured[identity] for identity in generation if identity in measured]
        conformance[system]=dict(
            generation_targets=len(generation),
            valid_completions=sum(row['schema_valid'] is True for row in completed),
            invalid_outputs=sum(row['schema_valid'] is False for row in completed),
            no_document=sum(row['schema_valid'] is None for row in completed),
            unmeasured_generation=sorted(generation-set(measured)),
            rejection_targets=len(rejections),
            matching_rejection_codes=sum(identity in measured
                and measured[identity]['result']!='success'
                and measured[identity]['failure_code']==tasks[identity]['target_outcome']
                for identity in rejections),
            unmeasured_rejections=sorted(rejections-set(measured)))
    return dict(raw_path=str(raw_path),raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                manifest_sha256=manifest_hash,
                completion_policy=raw.get('completion_policy','source_grounded'),
                conformance=conformance,
                observed_matrix=dict(tasks=observed_tasks,systems=observed_systems,missing_pairs=missing,
                                     note='Observed subset only; does not assert that all intended tasks were run'),
                scorer_sha256=hashlib.sha256(Path(__file__).with_name('semantic_scoring.py').read_bytes()).hexdigest(),
                validator_adapter_sha256=hashlib.sha256(Path(__file__).with_name('schema_validation.py').read_bytes()).hexdigest(),
                scope='Selected development tasks; not representative coverage or warm serving performance',results=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path);parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    report=analyze(args.raw,args.manifest)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"Revalidated {len(report['results'])} synced result rows")


if __name__=='__main__':main()
