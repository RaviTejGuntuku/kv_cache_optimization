"""One paired-performance block; run in a frozen control/optimized source tree."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from implementation.completion_certificate import policy_values
from implementation.headroom_replay import write_immutable
from implementation.prompt_optimization_tacc import LocalEvaluator
from implementation.prompt_template_bundle import load_template_bundle
from implementation import resident_experiment as resident
from implementation.run_semantic_tasks import COMPILED_SCHEMA_CACHE
from implementation.targeted60_experiment import prepare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--arm',choices=['control','optimized'],required=True)
    p.add_argument('--repetition',type=int,required=True)
    p.add_argument('--session-deadline',type=float,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    selection=json.loads(a.selection.read_text())
    args=SimpleNamespace(output=a.output,model=selection['model'],seed=0,strict_determinism=True,
        weight_precision='bf16',stage='compare',generation_seconds=180,session_deadline=a.session_deadline)
    e=LocalEvaluator(args)
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    policy=policy_values({'max_value_bytes':4096})
    tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    tasks=[next(t for t in tasks if t['id']==i) for i in selection['selected']]
    if a.smoke:tasks=tasks[:1]
    else:
        shift=a.repetition%len(tasks);tasks=tasks[shift:]+tasks[:shift]

    def make(task):
        with COMPILED_SCHEMA_CACHE.disabled():
            h,prep=prepare(task,'ours',None,e.vocabulary,e.tokenizer,e.model.config.vocab_size,policy)
        if h is None:raise AssertionError(('PREPARATION_FAILED',task['id'],prep))
        return h,prep

    def run(task,h,start):
        row=resident.evaluate(task,'ours',h,None,e.model,e.tokenizer,e.backend,e.session_type,
            e.seconds_remaining(),0,interface='semantic_questions',decoding='greedy',schema_context='omit',
            model_id=e.model_id,model_revision=e.revision,weight_precision='bf16',template_bundle=bundle,
            context_mode='preserve',request_started_at=start)
        # Both trees expose the same validation-end timestamp; scoring and
        # record serialization are outside this measurement.
        row['end_to_end_seconds']=row['timing']['validated_fulfillment_at']-start
        row.update(arm=a.arm,repetition=a.repetition,task=task['id'])
        return row

    warm=dict(id='synthetic-warmup',schema={'type':'string','maxLength':4},
              input={'prompt_or_description':'Return the string abc.'})
    h,_=make(warm)
    try:w=run(warm,h,time.monotonic())
    finally:h.close()
    write_immutable(a.output/'warmup.json',w)
    if w['status']!='valid_completion':raise AssertionError('WARMUP_FAILED')
    for task in tasks:
        # Precompiled artifacts are prepared outside their request timers.
        resident_handle,resident_prep=make(task)
        try:
            regimes=['compile_included','precompiled']
            if a.repetition%2:regimes.reverse()
            for regime in regimes:
                stem=task['id']+'__'+regime
                write_immutable(a.output/'started'/f'{stem}.json',dict(started_at=time.time()))
                e.seconds_remaining();e.backend.seed_phase(0)
                import torch
                torch.cuda.synchronize()
                started=time.monotonic()
                if regime=='compile_included':h,prep=make(task)
                else:h,prep=resident_handle,resident_prep
                try:row=run(task,h,started)
                finally:
                    if regime=='compile_included':h.close()
                row.update(regime=regime,preparation=prep,smoke=a.smoke,
                           measurement='request start to validated document; model load/scoring excluded')
                write_immutable(a.output/'evaluations'/f'{stem}.json',row)
                print('CELL',a.arm,a.repetition,task['id'],regime,row['status'],row['end_to_end_seconds'],flush=True)
                if row['status']!='valid_completion':raise AssertionError('CORRECTNESS_GATE_FAILED')
        finally:resident_handle.close()
    write_immutable(a.output/'complete.json',dict(cells=len(tasks)*2,finished_at=time.time()))


if __name__=='__main__':main()
