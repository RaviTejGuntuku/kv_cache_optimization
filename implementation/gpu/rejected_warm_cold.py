"""SchemaMason-only measurements on a frozen previously refused cohort."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from implementation import resident_experiment as resident
from implementation import targeted60_experiment as shared
from implementation.headroom_replay import write_immutable
from implementation.original60_deterministic_comparison import semantic_result
from implementation.prompt_optimization_tacc import LocalEvaluator
from implementation.prompt_template_bundle import load_template_bundle
from implementation.revised60_semantic_scoring import score
from implementation.schemamason_telemetry import finish
from scripts.check_schemamason_per_hole import hole_limits


def measure(ev, task, bundle, destination):
    """Cold includes preparation; warm reuses that artifact, never document KV."""
    artifact = None
    rows = []
    try:
        import torch
        torch.cuda.synchronize()
        write_immutable(destination/'reservation.json', dict(modes=['cold','warm'], retries=0))
        began = time.monotonic()
        artifact, prep = shared.prepare(task, 'ours', None, ev.vocabulary,
            ev.tokenizer, ev.model.config.vocab_size, max_hole_tokens=512,
            context_headroom_tokens=8, hole_token_limits=hole_limits(task['schema']))
        write_immutable(destination/'preparation.json', prep)
        for mode in ('cold', 'warm'):
            if mode == 'warm':
                import torch
                torch.cuda.synchronize()
                began = time.monotonic()
            if prep['status'] != 'prepared':
                row = dict(prep, id=task['id'], system='ours', generation_ran=False)
                if mode == 'warm':
                    row.update(status='not_run_no_precompiled_artifact', reason=prep['status'])
            else:
                row = resident.evaluate(task, 'ours', artifact, None, ev.model,
                    ev.tokenizer, ev.backend, ev.session_type, ev.seconds_remaining(), 0,
                    interface='semantic_questions', decoding='greedy', schema_context='omit',
                    model_id=ev.model_id, model_revision=ev.revision, weight_precision='bf16',
                    template_bundle=bundle, request_started_at=began,
                    checkpoint=lambda snap: write_immutable(destination/mode/'checkpoints'/f'{time.time_ns()}.json', snap))
            elapsed = time.monotonic()-began
            finish(row, ev.tokenizer)
            row['legacy_semantic_score'] = row.pop('semantic_score', None)
            row['semantic_score'], row['semantic_extraction'] = semantic_result(task, row, score)
            row.update(measurement_mode=mode, retries=0, fresh_document_kv=True)
            timing = row.setdefault('timing', {})
            preparation_seconds = prep['preparation_seconds'] if mode=='cold' else 0
            timing.update(measured_end_to_end_seconds=(timing['validated_request_seconds']+preparation_seconds
                if 'validated_request_seconds' in timing else elapsed),
                instrumented_wrapper_seconds=elapsed, includes_schema_preparation=mode=='cold',
                schema_preparation_seconds=preparation_seconds)
            row['joint_valid'] = row.get('schema_valid') is True and row['semantic_score'].get('passed') is True
            write_immutable(destination/mode/'result.json', row)
            rows.append(row)
            print('RESULT',task['id'],mode,row['status'],round(elapsed,3),flush=True)
        if all(r['status']=='valid_completion' for r in rows):
            streams = [[(c['input_ids'],c['output_ids']) for c in r['calls']] for r in rows]
            equal = streams[0] == streams[1]
            write_immutable(destination/'determinism.json', dict(cold_warm_token_streams_identical=equal))
            if not equal:raise RuntimeError('COLD_WARM_DETERMINISM_MISMATCH')
        return rows
    finally:
        if artifact is not None:artifact.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,choices=['Qwen/Qwen3-8B','Qwen/Qwen3-4B'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-revision',required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    key='qwen8b' if a.model.endswith('8B') else 'qwen4b'
    cohort=json.loads(Path('experiments/specs/rejected_warm_cold_20261209/cohort.json').read_text())[key]
    tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    tasks=[t for t in tasks if t['id'] in cohort]
    assert len(tasks)==len(cohort)==52
    write_immutable(a.output/'manifest.json',dict(model=a.model,source_revision=a.source_revision,
        systems=['ours'],cohort=cohort,seed=0,strict_determinism=True,weight_precision='bf16',
        reasoning=False,decoding='greedy',modes=['cold','warm'],attempts_per_mode=1,
        max_hole_tokens=512,context_headroom_tokens=8,
        hole_token_limits={t['id']:hole_limits(t['schema']) for t in tasks},
        timing='Cold includes schema preparation and validated request; warm reuses artifact with fresh KV. Model loading excluded.'))
    args=SimpleNamespace(model=a.model,output=a.output,session_deadline=None,generation_seconds=300,
        seed=0,strict_determinism=True,weight_precision='bf16',stage='compare')
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    ev=LocalEvaluator(args)
    try:
        smoke=dict(id='synthetic-ours-smoke',input={'kind':'extraction','prompt_or_description':'Return color blue and count 2.'},
            schema={'type':'object','properties':{'color':{'enum':['red','blue']},'count':{'type':'integer','minimum':0,'maximum':3}},
                    'required':['color','count'],'additionalProperties':False},reference={'color':'blue','count':2})
        rows=measure(ev,smoke,bundle,a.output/'smoke')
        assert all(r.get('schema_valid') is True for r in rows),'SCHEMAMASON_SMOKE_FAILED'
        write_immutable(a.output/'smoke-gate.json',dict(passed=True,systems=['ours']))
        for i,task in enumerate(tasks,1):
            print('STAGE',i,len(tasks),task['id'],flush=True)
            rows=measure(ev,task,bundle,a.output/'evaluations'/task['id'])
            allowed={'valid_completion','execution_configuration_rejection','compiler_rejection','not_run_no_precompiled_artifact'}
            if any(r['status'] not in allowed for r in rows):
                raise RuntimeError('UNEXPECTED_OUTCOME: '+str([(r['measurement_mode'],r['status']) for r in rows]))
        write_immutable(a.output/'complete.json',dict(tasks=len(tasks),modes=2,finished_at=time.time()))
    finally:ev.close()

if __name__=='__main__':main()
