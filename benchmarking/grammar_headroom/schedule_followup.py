"""Materialize balanced condition blocks; main budgets require measured pilot input."""
import argparse
import json
from pathlib import Path
from benchmarking.grammar_headroom.journal import atomic_json


def condition(prepared,task,policy,retention,engine,seconds):
    return dict(task_id=task['task_id'],model=prepared['model'],input_ids=task['input_ids'],
        prompt=task['prompt'],schema=task['schema'],schema_support_verified=task['schema_support_verified'],
        output_mode=task['output_mode'],policy=policy,retention=retention,constraint_engine=engine,
        case_seconds=seconds,seed=0,replicate=0,runtime='transformers-4.57.1-sdpa-bf16',
        xgrammar_version=prepared['xgrammar_version'],prefill='full_then_prune',recent_fraction=.5)


def blocks(prepared,budgets,pilot=False):
    tasks=prepared['tasks']
    reference=prepared['model']['id']=='mistralai/Mistral-Small-24B-Instruct-2501'
    if pilot:
        supported=[t for t in tasks if t['output_mode']=='structured' and t['schema_support_verified']]
        ordered=sorted(supported,key=lambda t:(len(t['input_ids']),t['task_id']))
        chosen=[ordered[0],ordered[len(ordered)//2],ordered[-1]]
        cells=[]
        for task in chosen:
            for engine in ['none','xgrammar']:
                cells.append(condition(prepared,task,'full_kv',1.,engine,budgets['pilot']))
        for policy in ([] if reference else ['fifo','h2o']):
            for engine in ['none','xgrammar']:
                cells.append(condition(prepared,chosen[1],policy,.5,engine,budgets['pilot']))
        yield 'pilot',cells
        return
    reference=prepared['model']['id']=='mistralai/Mistral-Small-24B-Instruct-2501'
    for batch in range(10):
        selected=[t for t in tasks if t['batch']==batch]
        for stage,settings in [('full',[('full_kv',1.)]),('50',[('fifo',.5),('h2o',.5)]),
                               ('25',[('fifo',.25),('h2o',.25)]),('75',[('fifo',.75),('h2o',.75)])]:
            if reference and stage!='full':continue
            cells=[]
            for task in selected:
                band='short' if len(task['input_ids'])<1024 else 'medium' if len(task['input_ids'])<4096 else 'long'
                seconds=budgets[band]
                engines=['none','xgrammar'] if task['output_mode']=='structured' and task['schema_support_verified'] else ['none']
                for policy,retention in settings:
                    for engine in engines:cells.append(condition(prepared,task,policy,retention,engine,seconds))
            yield f'batch-{batch:02d}-{stage}',cells


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepared',type=Path,required=True)
    ap.add_argument('--budgets',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    prepared=json.loads(a.prepared.read_text());budgets=json.loads(a.budgets.read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    for name,conditions in blocks(prepared,budgets,a.pilot):
        atomic_json(a.output/(name+'.json'),dict(model=prepared['model'],conditions=conditions,
            phase='pilot' if a.pilot else 'main',task_manifest_sha256=prepared['task_manifest_sha256']))
