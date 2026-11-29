"""Frozen CPU-only compile audit. Run from repository root; no compilation deadline."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path('experiments/results/20261127_completion_expanded/before')
META=json.loads((ROOT/'metadata.json').read_text())
COMPILER=(ROOT/'compiler.exe').resolve()
sha=lambda data:hashlib.sha256(data).hexdigest()
assert sha(COMPILER.read_bytes())==META['compiler_sha256']
EXPANDED=Path('experiments/specs/expanded_comparison/tasks.json')
CONTRACT=Path('docs/benchmark_contract_tasks/tasks.json')
PRIOR=Path('experiments/results/20261126_expanded_gpu/full-8192.json')
prior=json.loads(PRIOR.read_text())
prior_sha256=sha(PRIOR.read_bytes())
assert prior['manifest_sha256']==META['manifest_sha256'][str(EXPANDED)]
assert prior['numeric_profile']==META['profiles']['expanded72']['numeric_profile']
assert prior['generation_limits']['output_bytes']==META['profiles']['expanded72']['max_output_bytes']
old={r['id']:r for r in prior['results'] if r['system']=='ours_local_masks'}


def previous_compile(row):
    result=row['result']
    if result['status']=='success' or row.get('trace'):
        return 'compiled'
    if result.get('code') in ['CONSTRUCTION_UNAVAILABLE','UNSUPPORTED_COMBINATION','UNSUPPORTED_FEATURE','UNSUPPORTED_KEYWORD','UNSUPPORTED_DIALECT','INVALID_SCHEMA','MISSING_DEPENDENCY','NO_INSTANCE_WITHIN_LIMITS','UNSATISFIABLE_SCHEMA']:
        return 'rejected'
    return 'unknown'


all_rows=[]
for suite,manifest in [('expanded72',EXPANDED),('contract24_default',CONTRACT),('contract24_numeric',CONTRACT)]:
    assert sha(manifest.read_bytes())==META['manifest_sha256'][str(manifest)]
    tasks=json.loads(manifest.read_text())['tasks']
    profile=META['profiles'][suite]
    folder=ROOT/suite;folder.mkdir(exist_ok=True)
    rows=[]
    for index,task in enumerate(tasks):
        stem=folder/task['id']
        assert sha(json.dumps(task['schema'],sort_keys=True).encode())==task['schema_sha256']
        schema=stem.with_suffix('.schema.json');schema.write_text(json.dumps(task['schema'])+'\n')
        raw=stem.with_suffix('.response.json');err=stem.with_suffix('.stderr.txt')
        command=[str(COMPILER),str(schema),str(profile['max_output_bytes'])]
        if profile['numeric_profile'] is not None:command.append(json.dumps(profile['numeric_profile']))
        print('START',suite,index+1,len(tasks),task['id'],flush=True)
        started=time.monotonic()
        with raw.open('wb') as out,err.open('wb') as stderr:
            process=subprocess.Popen(command,stdout=out,stderr=stderr)
            while True:
                try:
                    exit_code=process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    print('RUNNING',suite,task['id'],round(time.monotonic()-started,1),'seconds',flush=True)
        elapsed=time.monotonic()-started
        raw_bytes=raw.read_bytes()
        response=json.loads(raw_bytes)
        result={k:v for k,v in response.items() if k!='artifact'}
        row=dict(suite=suite,id=task['id'],benchmark=task['benchmark'],upstream_id=task.get('upstream_id'),target=task['target_outcome'],schema_sha256=task['schema_sha256'],profile=profile,result=result,compiled=response.get('status')=='compiled',seconds=elapsed,exit_code=exit_code,stdout_sha256=sha(raw_bytes),stdout_bytes=len(raw_bytes),compiler_sha256=META['compiler_sha256'],stderr=err.read_text(),schema_file=str(schema))
        if response.get('artifact') is not None:
            a=response['artifact'];row['artifact_metadata']={k:a.get(k) for k in ['version','max_output_bytes','numeric_profile','max_recursive_calls','format_mode','source_dialect_profile']}
        if suite=='expanded72':
            before=old[task['id']];assert before['schema_sha256']==task['schema_sha256']
            prior_status=previous_compile(before)
            row['comparison']=dict(source=str(PRIOR),source_sha256=prior_sha256,schema_and_numeric_byte_profile_match=True,prior_compile_status=prior_status,prior_result=before['result'] if prior_status!='compiled' else {'status':'compiled_inferred_from_runtime_execution'},transition=prior_status+' -> '+('compiled' if row['compiled'] else 'rejected'))
        with gzip.open(str(raw)+'.gz','wb') as compressed:compressed.write(raw_bytes)
        raw.unlink()
        row['raw_response_gzip']=str(raw)+'.gz'
        stem.with_suffix('.result.json').write_text(json.dumps(row,indent=2)+'\n')
        rows.append(row);all_rows.append(row)
        print('DONE',suite,task['id'],result,round(elapsed,3),flush=True)
        (folder/'summary.json').write_text(json.dumps(dict(complete=len(rows)==len(tasks),expected=len(tasks),finished=len(rows),compiled=sum(r['compiled'] for r in rows),errors=dict(collections.Counter(r['result'].get('code') for r in rows if not r['compiled'])),rows=rows),indent=2)+'\n')
(ROOT/'all-results.json').write_text(json.dumps(dict(scope=META['scope'],metadata=META,rows=all_rows),indent=2)+'\n')
print('ALL_COMPLETE',len(all_rows),flush=True)
