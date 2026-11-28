"""CPU preflight for a frozen GPU task manifest; never loads a learned model."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from implementation.task_manifest import load_manifest
from implementation.run_semantic_tasks import compile_schema, COMPILER, RUNTIME, exact_json
from implementation.probe_generation import probe


def preflight(manifest_path, numeric_profile=None):
    manifest=load_manifest(manifest_path)
    rows=[]
    with tempfile.TemporaryDirectory() as directory:
        source=Path(directory)/'schema.json'
        for task in manifest['tasks']:
            source.write_text(exact_json(task['schema']))
            compiled=compile_schema(source,8192,numeric_profile)
            target=task['target_outcome']
            passed=(compiled['status']=='compiled' if target=='valid_task_completion'
                    else compiled.get('code')==target)
            row=dict(id=task['id'],schema_origin=task.get('schema_origin','original'),
                     target=target,compilation={k:v for k,v in compiled.items() if k!='artifact'},
                     passed=passed,probes=[])
            if passed and target=='valid_task_completion':
                case=dict(id=task['id'],schema=task['schema'],
                          task=task['input']['prompt_or_description'],source='',
                          max_output_bytes=8192,numeric_profile=numeric_profile)
                for fixture in task['probes']:
                    result=probe(case,fixture['instance'])
                    agrees=result['accepted_value']==fixture['expected_valid']
                    row['probes'].append(dict(expected_valid=fixture['expected_valid'],
                                              result=result,passed=agrees))
                    row['passed'] &= agrees
            rows.append(row)
    return dict(scope='CPU compilation and native fixture reachability; no GPU/model evidence',
                manifest=str(manifest_path),manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                binary_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [COMPILER,RUNTIME]},
                numeric_profile=numeric_profile,max_output_bytes=8192,
                passed=all(row['passed'] for row in rows),tasks=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--numeric-profile',type=json.loads)
    args=parser.parse_args()
    report=preflight(args.manifest,args.numeric_profile)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(exact_json(report)+'\n')
    print(json.dumps(dict(passed=report['passed'],tasks=len(report['tasks']),
                         probes=sum(len(t['probes']) for t in report['tasks']))))
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':main()
