"""Assemble disjoint GPU-worker/batch raw artifacts without changing any answer."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

from .analyze_schema_stress import validate, generation_hashes
from .run_schema_stress import write
from .schema_stress_protocol import grid


def merge(inputs, output):
    manifests=[json.loads((p/'run_manifest.json').read_text()) for p in inputs]
    first=manifests[0]
    same=['experiment','phase','spec_root','task_manifest_sha256','budgets',
          'packages','platform','gpu','attention_recording','attention_backend','seed',
          'structure_policy','schema_policy','compiler_options']
    for path,m in zip(inputs,manifests):
        if not validate(path)['passed']:
            raise ValueError('Worker/batch failed validation: '+str(path))
        if any(m.get(k)!=first.get(k) for k in same) or generation_hashes(m.get('code_hashes',{}))!=generation_hashes(first.get('code_hashes',{})):
            raise ValueError('Worker/batch protocol mismatch: '+str(path))
    tasks=json.loads((Path(first['spec_root'])/'tasks.json').read_text())
    task_ids={tid for m in manifests for tid in m['batch_task_ids']}
    expected=[c for c in grid(tasks,first['phase']) if c['task']['task_id'] in task_ids]
    planned=[c for m in manifests for c in m['planned_cells']]
    by_id={c['attempt_id']:c for c in planned}
    if len(by_id)!=len(planned) or by_id!={c['attempt_id']:c for c in expected}:
        raise ValueError('Overlapping, missing or unexpected worker/batch cells')
    output.mkdir(parents=True,exist_ok=False)
    (output/'raw').mkdir()
    for i,(path,m) in enumerate(zip(inputs,manifests)):
        for raw in (path/'raw').glob('*/final.json'):
            shutil.copytree(raw.parent,output/'raw'/raw.parent.name)
        write(output/'raw'/f'source-{i}.manifest.json',m)
    combined=copy.deepcopy(first)
    for key in ['worker_index','workers']:
        combined.pop(key,None)
    combined.update(planned_cells=expected,
                    job_id=os.environ.get('SLURM_JOB_ID',first.get('job_id')),
                    batch_task_ids=[t['task_id'] for t in tasks if t['task_id'] in task_ids],
                    started_at=min(m['started_at'] for m in manifests),
                    finished_at=max(m['finished_at'] for m in manifests),
                    source_runs=[str(p) for p in inputs],
                    job_ids=sorted({j for m in manifests for j in m.get('job_ids',[m.get('job_id')]) if j}),
                    parallel_workers=max(m.get('parallel_workers',m.get('workers',1)) for m in manifests))
    combined['assembly_code_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in [Path(__file__),Path(__file__).with_name('analyze_schema_stress.py')]}
    write(output/'run_manifest.json',combined)
    report=validate(output)
    if not report['passed']:
        raise ValueError('Combined raw validation failed: '+json.dumps(report))
    write(output/'summary.json',report)
    print('STAGE assembled '+str(output)+' '+str(len(expected))+' cells',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('inputs',nargs='+',type=Path)
    args=parser.parse_args()
    merge(args.inputs,args.output)


if __name__=='__main__':
    main()
