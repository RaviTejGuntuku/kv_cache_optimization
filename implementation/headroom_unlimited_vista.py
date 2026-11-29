"""Separate, single-attempt Vista diagnostic without artificial token budgets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import types

from implementation import headroom_replay as replay
from implementation.run_semantic_tasks import COMPILER, RUNTIME, exact_json
from implementation.unlimited_session import unlimited_session_class

SELECTION = Path('experiments/specs/headroom_unlimited_vista/selection.json')
EXPERIMENT = 'vista-unlimited-concise-v1'


def selected_cells(manifest, hashes, model, tasks, deadline):
    selected = json.loads(SELECTION.read_text())['cases']
    allowed = {(c['model'], c['task_id']): c for c in selected}
    cells = replay.plan(manifest, model, hashes, tasks, ['ours'])
    result = []
    for cell in cells:
        original = allowed.get((model, cell['task_id']))
        if original is None:
            raise ValueError('Requested task is outside the frozen incomplete selection')
        assert cell['attempt_id'] == original['original_attempt_id']
        config = dict(experiment_id=EXPERIMENT, answer_tokens=None, reasoning_tokens=None,
                      request_seconds=None, hole_prompt_interface='concise-v1')
        identity = replay.digest([EXPERIMENT, cell['attempt_id'], config])[:24]
        result.append(dict(cell, phase='unlimited_diagnostic', attempt_id=identity,
            primary_attempt_id=cell['attempt_id'], original_sha256=original['original_sha256'],
            experiment_config=dict(config, allocation_deadline_epoch=deadline)))
    return result


def atomic_progress(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pending')
    temporary.write_text(exact_json(value)+'\n')
    os.replace(temporary, path)


def classify(row):
    if row.get('stop_reason') in ('request_deadline', 'allocation_walltime'):
        row.update(status='allocation_walltime', stop_reason='Slurm allocation reserve reached')
    if (row.get('our_result') or {}).get('code') == 'CONTEXT_LIMIT_EXCEEDED':
        row['status'] = 'context_limit'
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=dict(replay.MODEL_REGISTRY))
    parser.add_argument('--tasks', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--session-deadline', type=float, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--reservation-root', type=Path, default=Path('/scratch/headroom-unlimited-reservations-v1'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    snapshot, manifest, representations, hashes = replay.load_inputs()
    cells = selected_cells(manifest, hashes, args.model, args.tasks, args.session_deadline)
    if args.smoke:
        schema = dict(type='object', properties=dict(mode=dict(enum=['red','blue']),
            count=dict(type='integer', minimum=0, maximum=3)), required=['mode','count'], additionalProperties=False)
        cell = dict(cells[0], task_id='synthetic-unlimited-smoke',
            attempt_id=replay.digest([EXPERIMENT, args.model, 'synthetic-smoke'])[:24], phase='synthetic_smoke')
        cell['schema_sha256'] = hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest()
        cell['smoke_selection_parent'] = cell.pop('primary_attempt_id')
        cell.pop('original_sha256',None)
        representations = {cell['task_id']:dict(effective_schema=schema, backend_schema=schema)}
        cells = [cell]
    if args.dry_run:
        print(json.dumps(dict(cells=cells, states={c['attempt_id']:replay.attempt_state(args.output,c) for c in cells}),indent=2))
        return
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Requires a Vista allocation')
    def is_unstarted(cell):
        return (replay.attempt_state(args.output,cell)=='pending' and
                (args.smoke or not (args.reservation_root/(cell['attempt_id']+'.json')).exists()))
    pending = [c for c in cells if is_unstarted(c)]
    if not pending:
        print('NO_UNSTARTED_CASES; no retries', flush=True)
        return
    contract = args.output/'selection-manifest.json'
    selection = dict(experiment_id=EXPERIMENT, smoke=args.smoke,
                     selection_sha256=hashlib.sha256(SELECTION.read_bytes()).hexdigest(), **hashes)
    if contract.exists():
        if json.loads(contract.read_text()) != selection:
            raise ValueError('Output ledger belongs to a different configuration')
    else:
        replay.write_immutable(contract, selection)
    import torch
    import xgrammar
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Expected one visible Vista GPU')
    torch.set_num_threads(8)
    revision = dict(replay.MODEL_REGISTRY)[args.model]
    print('STAGE model_load',args.model,revision,flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model,revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model,revision=revision,
        dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    frozen = replay.frozen_module(snapshot['implementation']['session.py'],'unlimited_frozen_session')
    adapter = types.SimpleNamespace(**vars(frozen))
    base_session = unlimited_session_class(frozen)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos,list) else [eos])
    info = xgrammar.TokenizerInfo.from_huggingface(tokenizer,vocab_size=model.config.vocab_size,stop_token_ids=sorted(eos))
    vocabulary = args.output/'vocabularies'/(args.model.replace('/','--')+'.json')
    vocabulary_hash = replay.export_vocabulary(info,tokenizer,eos,vocabulary)
    paths = [Path(__file__),Path('implementation/unlimited_session.py'),Path('implementation/headroom_replay.py'),
             Path('implementation/headroom_replay_ours.py'),Path('implementation/concise_hole_prompt.py')]
    metadata = dict(experiment_id=EXPERIMENT,model=args.model,revision=revision,**hashes,
        job_id=os.environ['SLURM_JOB_ID'],allocation_deadline=args.session_deadline,
        gpu=torch.cuda.get_device_name(),context=model.config.max_position_embeddings,
        packages={n:replay.importlib.metadata.version(n) for n in ['torch','transformers','xgrammar','llguidance','jsonschema']},
        binary_sha256={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in [('compiler',COMPILER),('runtime',RUNTIME),('mask_server',RUNTIME.with_name('mask-server'))]},
        code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        vocabulary_sha256=vocabulary_hash,planned_cells=cells,budgets=dict(reasoning=None,final=None,request_seconds=None),
        scope='New implementation/platform/unlimited-token diagnostic; no replacement of original results; actual context and generation-byte limits retained.')
    run_path = args.output/'runs'/args.model.replace('/','--')/(str(time.time_ns())+'.json')
    replay.write_immutable(run_path,metadata)
    for cell in pending:
        if time.time() >= args.session_deadline:
            print('ALLOCATION_RESERVE_REACHED; untouched cases remain unstarted',flush=True)
            break
        if not is_unstarted(cell):
            continue
        if not args.smoke:
            try:
                replay.write_immutable(args.reservation_root/(cell['attempt_id']+'.json'),
                    dict(cell, reserved_at=time.time(), run_metadata=str(run_path), output=str(args.output)))
            except FileExistsError:
                print('ALREADY_RESERVED_ELSEWHERE; skipping',cell['attempt_id'],flush=True)
                continue
        replay.write_immutable(args.output/'started'/(cell['attempt_id']+'.json'),dict(cell,started_at=time.time(),run_metadata=str(run_path)))
        state = dict(cell=cell,completed_calls=[],active_call=None)
        checkpoint_path = args.output/'checkpoints'/(cell['attempt_id']+'.json')
        def checkpoint(call):
            state['active_call']=call
            if call['checkpoint_kind']=='end':
                state['completed_calls'].append(call)
                state['active_call']=None
            atomic_progress(checkpoint_path,state)
        class Session(base_session):
            def __init__(self,*positional,**kwargs):
                super().__init__(*positional,checkpoint=checkpoint,**kwargs)
        adapter.Session=Session
        print('CASE_START',cell['attempt_id'],cell['task_id'],flush=True)
        with torch.inference_mode():
            row=classify(replay.run_attempt(model,tokenizer,cell,representations[cell['task_id']],adapter,{},vocabulary))
        row.update(run_metadata=str(run_path),binary_sha256=metadata['binary_sha256'],code_sha256=metadata['code_sha256'],
                   context_limit=model.config.max_position_embeddings,vocabulary_sha256=vocabulary_hash)
        replay.write_immutable(args.output/'attempts'/(cell['attempt_id']+'.json'),row)
        print('CASE_DONE',cell['task_id'],row['status'],row.get('schema_valid'),row['reasoning_tokens'],row['final_tokens'],row['timings']['T_request'],flush=True)
        if args.smoke and (row['status']!='success' or row.get('schema_valid') is not True):
            raise RuntimeError('Synthetic smoke did not produce valid output')
        if row['status']=='runtime_failure':
            raise RuntimeError('Runtime error preserved; stop before further cases')
        if row['status']=='allocation_walltime':
            break
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
