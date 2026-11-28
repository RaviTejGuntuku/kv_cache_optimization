"""Mac-only expansion from an accepted pilot; freezes timing budgets and sweep order."""
import argparse
import json
from pathlib import Path
from benchmarking.grammar_headroom.journal import atomic_json
from benchmarking.grammar_headroom.schedule_followup import blocks


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--prepared',type=Path,required=True);a=ap.parse_args()
    gate=json.loads((a.run/'pilot-gate.json').read_text())
    if not gate['passed']:raise ValueError('Pilot gate has not passed; main expansion refused')
    models=['qwen8','mistral7','qwen14','mistral24'];paths={};budget_report={}
    for model in models:
        prepared=json.loads((a.prepared/model/'prepared.json').read_text())
        budgets={band:metrics['proposed_case_seconds'] for band,metrics in gate['timings'][model].items()}
        budget_report[model]=budgets
        for name,conditions in blocks(prepared,budgets):
            path=a.prepared/model/'blocks'/(name+'.json')
            value=dict(model=prepared['model'],conditions=conditions,phase='main',
                task_manifest_sha256=prepared['task_manifest_sha256'])
            if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Frozen main manifest changed: '+str(path))
            atomic_json(path,value);paths[model,name]=str(path)
    plan=[]
    for batch in range(10):
        for stage in ['full','50','25','75']:
            for model in models:
                name=f'batch-{batch:02d}-{stage}'
                if (model,name) not in paths:continue
                plan.append(dict(name=f'main_{name}_{model}',manifest=paths[model,name]))
    atomic_json(a.run/'main-budgets.json',budget_report)
    atomic_json(a.prepared/'main-plan.json',dict(phase='main',blocks=plan))
    print('FROZEN_MAIN_BLOCKS',len(plan))


if __name__=='__main__':main()
