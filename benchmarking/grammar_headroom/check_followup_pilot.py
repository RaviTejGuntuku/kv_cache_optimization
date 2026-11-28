"""Mac-only pilot gate and timing report; never infers success from process exit."""
import argparse
import gzip
import json
from pathlib import Path
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.journal import Journal, atomic_json, condition_id


def check(root,prepared):
    checks=[];timings={}
    for name in ['qwen8','mistral7','qwen14','mistral24']:
        directory=root/('pilot_'+name)
        manifest=json.loads((prepared/name/'blocks/pilot.json').read_text())
        records=Journal(directory/'attempts').records()
        latest={}
        for record in sorted(records,key=lambda r:r['finished_at']):latest[record['condition_id']]=record
        expected={condition_id(c) for c in manifest['conditions']}
        smoke=directory/'smoke.json'
        checks.append(dict(model=name,check='native_greedy',passed=smoke.exists() and json.loads(smoke.read_text()).get('native_equivalence',False)))
        checks.append(dict(model=name,check='coverage',passed=expected<=set(latest),have=len(expected&set(latest)),expected=len(expected)))
        complete=[]
        for ident in expected&set(latest):
            record=latest[ident];condition=record['condition']
            if record['completion']=='infrastructure_error':
                checks.append(dict(model=name,check='infrastructure',passed=False,attempt=record['attempt_id']))
            if record['completion']=='complete':
                complete.append(record)
                if condition['constraint_engine']=='xgrammar':
                    try:
                        parsed=json.loads(record['output'])
                        valid=validator_for(condition['schema'])(condition['schema']).is_valid(parsed)
                    except (ValueError,TypeError):valid=False
                    checks.append(dict(model=name,check='enforced_original_schema',passed=valid,attempt=record['attempt_id']))
            if condition['policy']!='full_kv':
                trace=directory/'attempts'/record['attempt_id']/'steps.jsonl.gz'
                with gzip.open(trace,'rt') as f:
                    first=json.loads(next(f))
                    full=first['retained_kv_bytes']+sum(e['bytes'] for e in first['evictions'])
                    per_token=full/len(condition['input_ids'])
                    within=first['retained_kv_bytes']+first['metadata_bytes']<=full*condition['retention']
                    for line in f:
                        step=json.loads(line)
                        reference=per_token*(len(condition['input_ids'])+step['step'])
                        within=within and step['retained_kv_bytes']+step['metadata_bytes']<=reference*condition['retention']
                checks.append(dict(model=name,check='retained_byte_budget',passed=within,attempt=record['attempt_id']))
                checks.append(dict(model=name,check='physical_eviction',passed=bool(first['evictions']),attempt=record['attempt_id']))
        full_expected=sum(c['policy']=='full_kv' for c in manifest['conditions'])
        full_complete=sum(r['condition']['policy']=='full_kv' for r in complete)
        checks.append(dict(model=name,check='full_completion_fraction',passed=full_complete>=.8*full_expected,complete=full_complete,expected=full_expected))
        bands={'short':[],'medium':[],'long':[]}
        for r in complete:
            n=len(r['condition']['input_ids']);band='short' if n<1024 else 'medium' if n<4096 else 'long'
            bands[band].append(r['elapsed_seconds'])
        timings[name]={band:dict(completed_cases=len(values),max_seconds=max(values) if values else None,
            proposed_case_seconds=max({'short':120,'medium':240,'long':420}[band],int(max(values,default=0)*3+30))) for band,values in bands.items()}
    probe=root/'pilot_qwen8/interrupt_probe.json'
    preserved=False;retried=False
    if probe.exists():
        data=json.loads(probe.read_text())
        preserved=all((root/'pilot_qwen8'/relative).read_text()==value for relative,value in data['preserved_checksums'].items())
        retried=any(r.get('retry_of')==data['interrupted_attempt'] for r in Journal(root/'pilot_qwen8/attempts').records())
    checks.append(dict(check='interruption_restart',passed=preserved and retried))
    return dict(passed=all(c['passed'] for c in checks),checks=checks,timings=timings)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--prepared',type=Path,required=True);a=ap.parse_args()
    report=check(a.root,a.prepared);atomic_json(a.root/'pilot-gate.json',report)
    print(json.dumps(report,indent=2))
