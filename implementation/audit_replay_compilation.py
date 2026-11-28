"""Compile the frozen effective 2020-12 replay schemas, without a time cutoff.

This is CPU construction coverage, not model generation or schema-conformance
evidence. Original primary GPU measurements are never changed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=Path('experiments/specs/headroom44_202012/tasks.json'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a fresh output directory')
    args.output.mkdir(parents=True)
    # Freeze the executable so concurrent builds cannot change this audit.
    binary=args.output.resolve()/'compile.exe'
    binary.write_bytes(args.compiler.read_bytes());binary.chmod(0o755)
    source=args.manifest.read_bytes();tasks=json.loads(source)['tasks']
    profile=dict(significant_digits=16,min_order=-12,max_order=12)
    metadata=dict(scope='CPU compilation only; effective Draft 2020-12 replay schemas',
                  manifest_sha256=hashlib.sha256(source).hexdigest(),
                  compiler_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  max_output_bytes=32768,numeric_profile=profile,max_recursive_calls=128,
                  timeout=None,started_at=time.time())
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    rows=[]
    with tempfile.TemporaryDirectory() as td, (args.output/'results.jsonl').open('w') as log:
        path=Path(td)/'schema.json'
        for index,task in enumerate(tasks):
            path.write_text(json.dumps(task['schema']))
            print('START',index+1,len(tasks),task['id'],flush=True)
            start=time.monotonic()
            proc=subprocess.run([str(binary),str(path),'32768',json.dumps(profile)],
                                capture_output=True,text=True)
            elapsed=time.monotonic()-start
            try:
                response=json.loads(proc.stdout)
                result={k:v for k,v in response.items() if k!='artifact'}
            except (ValueError,AttributeError):
                result=dict(status='error',code='PROCESS_FAILURE',message=proc.stderr[:2000])
            row=dict(id=task['id'],schema_sha256=task['schema_sha256'],result=result,
                     elapsed_seconds=elapsed,returncode=proc.returncode,
                     response_bytes=len(proc.stdout.encode()))
            rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
            print('DONE',task['id'],result,round(elapsed,3),flush=True)
    summary=dict(total=len(rows),counts=dict(Counter(
        'compiled' if r['result']['status']=='compiled' else r['result'].get('code','error') for r in rows)))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
