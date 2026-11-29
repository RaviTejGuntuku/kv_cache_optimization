"""CPU fixture reachability on unchanged schemas; no learned-model measurement."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
from implementation.task_manifest import load_manifest
from implementation.run_semantic_tasks import COMPILER,RUNTIME,compile_schema,exact_json,parse_json
from implementation.probe_generation import probe
from implementation.schema_validation import validator_for


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('docs/benchmark_contract_tasks/tasks.json'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=load_manifest(args.manifest)
    profile=dict(significant_digits=16,min_order=-12,max_order=12)
    binaries={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [COMPILER,RUNTIME]}
    report=dict(mode='scripted_fixture_reachability',model_inference=False,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        binaries=binaries,numeric_profile=profile,max_output_bytes=8192,
        note='Canonical fixture serialization and oracle-assisted branch selection; not model accuracy or formal proof.',tasks=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        schema=Path(directory)/'schema.json'
        for task in manifest['tasks']:
            schema.write_text(exact_json(task['schema']))
            compiled=compile_schema(schema,8192,profile)
            row=dict(id=task['id'],schema_sha256=task['schema_sha256'],target=task['target_outcome'],
                     compiler_status=compiled['status'],compiler_code=compiled.get('code'),probes=[])
            if compiled['status']=='compiled':
                case=dict(id=task['id'],schema=task['schema'],task='',source='',max_output_bytes=8192,numeric_profile=profile)
                oracle=validator_for(task['schema'])
                for candidate in task.get('probes',[]):
                    # Decimal parsing preserves the exact numbers in the manifest.
                    value=parse_json(exact_json(candidate['instance']))
                    valid=oracle.is_valid(value)
                    if valid!=candidate['expected_valid']:raise ValueError('Probe oracle disagreement: '+task['id'])
                    result=probe(case,value)
                    row['probes'].append(dict(label=candidate['label'],oracle_valid=valid,**result))
            report['tasks'].append(row)
            args.output.write_text(exact_json(report)+'\n')
            print(task['id'],row['compiler_status'],[(p['oracle_valid'],p['accepted_value']) for p in row['probes']],flush=True)
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest for path,digest in binaries.items()):
        raise RuntimeError('Compiler/runtime changed during measurement')
    report['binary_identity_verified']=True
    args.output.write_text(exact_json(report)+'\n')


if __name__=='__main__':main()
