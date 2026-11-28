"""Actual compiler outcomes for a deterministic sample of cached whole schemas.

The old structural screen supplies eligibility, not expected compiler success.
No model generation or schema rewriting is performed. An optional observation
timeout reports an incomplete measurement, never a compiler rejection or UNSAT.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from benchmarking.grammar_headroom.audit_conservative_conditionals import schemas

ROOT=Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(row):
    return row['benchmark'],row['id'],row['schema_sha256']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--per-suite',type=int,default=4)
    parser.add_argument('--numeric-profile',type=json.loads,default=dict(significant_digits=16,min_order=-12,max_order=12))
    parser.add_argument('--max-output-bytes',type=int,default=8192)
    parser.add_argument('--include-certificate-cases',action='store_true')
    parser.add_argument('--timeout-seconds',type=float)
    args=parser.parse_args()
    if args.per_suite<1:parser.error('--per-suite must be positive')
    if args.timeout_seconds is not None and not 0<args.timeout_seconds<float('inf'):
        parser.error('--timeout-seconds must be finite and positive')
    if args.output.exists():parser.error('Output directory already exists; retain previous evidence and choose a new path')
    compiler= Path(os.environ.get("SCHEMA_COMPILER", str(ROOT/'implementation/_build/default/compiler/compile.exe')))
    profile_path=ROOT/'docs/draft202012_support_profile.json'
    profile=json.loads(profile_path.read_text())
    pools=defaultdict(list)
    for row in profile['rows']:
        if row['status']=='feature_candidate' or (args.include_certificate_cases and row['status']=='construction_certificate_required'):
            pools[row['benchmark']].append(row)
    selected=[]
    for suite,pool in sorted(pools.items()):
        ranked=sorted(pool,key=lambda r:(r['schema_sha256'],r['id']))
        selected.extend(ranked if suite=='ExtractBench' else ranked[:args.per_suite])
    wanted={identity(row):row for row in selected}
    loaded={}
    for meta,schema in schemas():
        key=identity(meta)
        if key not in wanted:continue
        actual=digest(json.dumps(schema,sort_keys=True).encode())
        if actual!=meta['schema_sha256']:raise ValueError('Source schema hash mismatch: '+str(key))
        loaded[key]=(meta,schema)
    if set(loaded)!=set(wanted):raise ValueError('Selected schemas missing from cached sources')
    args.output.mkdir(parents=True)
    metadata=dict(scope='Deterministic whole-schema compilation pilot; not generation or representative benchmark coverage',
        selection='Lowest schema hashes among selected screen dispositions per suite; all ExtractBench candidates',
        include_certificate_cases=args.include_certificate_cases,observation_timeout_seconds=args.timeout_seconds,
        per_suite=args.per_suite,policy_inventory=str(profile_path.relative_to(ROOT)),policy_inventory_sha256=digest(profile_path.read_bytes()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        compiler_sha256=digest(compiler.read_bytes()),numeric_profile=args.numeric_profile,max_output_bytes=args.max_output_bytes,
        candidate_pool_sizes={suite:len(pool) for suite,pool in sorted(pools.items())},selected=selected)
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    results=[]
    with tempfile.TemporaryDirectory() as tmp, (args.output/'results.jsonl').open('w') as output:
        for index,row in enumerate(selected):
            meta,schema=loaded[identity(row)]
            source=Path(tmp)/'schema.json';source.write_text(json.dumps(schema))
            stdout=Path(tmp)/'stdout';stderr=Path(tmp)/'stderr'
            command=[str(compiler),str(source),str(args.max_output_bytes),json.dumps(args.numeric_profile)]
            print(f"START {index+1}/{len(selected)} {row['benchmark']} {row['id']}",flush=True)
            start=time.perf_counter()
            timed_out=False
            with stdout.open('w') as out,stderr.open('w') as err:
                try:process=subprocess.run(command,stdout=out,stderr=err,timeout=args.timeout_seconds)
                except subprocess.TimeoutExpired:timed_out=True
            elapsed=time.perf_counter()-start
            raw=stdout.read_bytes()
            try:
                response=json.loads(raw)
                if not isinstance(response,dict) or response.get('status') not in {'compiled','error'}:
                    raise ValueError('Unexpected response shape')
                result={key:value for key,value in response.items() if key!='artifact'}
            except (ValueError,UnicodeDecodeError):
                result=dict(status='error',code='PROCESS_FAILURE',message=stderr.read_text()[:2000])
            if timed_out:
                result=dict(status='not_completed',code='OBSERVATION_TIMEOUT',
                            message='Audit observation limit reached; no compiler acceptance or satisfiability conclusion')
            elif process.returncode not in [0,1]:
                result=dict(status='error',code='PROCESS_FAILURE',message=stderr.read_text()[:2000])
            record=dict(benchmark=row['benchmark'],id=row['id'],schema_sha256=row['schema_sha256'],
                source_locator=meta['source'],screen_status=row['status'],elapsed_seconds=elapsed,
                returncode=None if timed_out else process.returncode,input_sha256=digest(source.read_bytes()),response_sha256=digest(raw),
                response_bytes=len(raw),compiler_result=result)
            results.append(record);output.write(json.dumps(record)+'\n');output.flush()
            print(f"DONE {index+1}/{len(selected)} {result['status']} {result.get('code','')} {elapsed:.3f}s",flush=True)
    summary={suite:dict(Counter('compiled_not_generation_tested' if r['compiler_result']['status']=='compiled'
        else r['compiler_result'].get('code','unknown_error') for r in results if r['benchmark']==suite))
        for suite in sorted(pools)}
    (args.output/'summary.json').write_text(json.dumps(dict(scope=metadata['scope'],by_benchmark=summary),indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
