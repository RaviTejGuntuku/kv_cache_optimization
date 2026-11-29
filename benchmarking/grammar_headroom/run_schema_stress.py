"""First-attempt schema study: GPU raw measurements only; analysis runs on Mac."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback

from .schema_stress_protocol import MODELS, StudyFailure, StructureFiller, worker_grid, parse_json, score

SPEC = Path(os.environ.get('SCHEMA_STRESS_SPEC','experiments/specs/20261108__benchmark_schema_stress'))


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=True, indent=2)+'\n')
    temp.replace(path)


def run_cell(session, cell, schema, folder, budgets):
    setting = cell['setting']
    prompt = ('Produce one JSON instance that validates against the following schema. '
              'Any valid instance is acceptable. Return only the final instance.\nSchema:\n'+json.dumps(schema))
    row = dict(**cell, prompt=prompt, schema=schema, output='', reasoning='', calls=[], decisions=[],
               status=None, started_at=time.time(), attention_recording=False)
    row['structure_policy']='canonical required fields; conditional expansion; extra keys only for minProperties' if setting['structure'] else None
    session.calls = []
    filler = None
    def progress(event):
        print('PROGRESS', cell['attempt_id'], json.dumps(event), flush=True)
    session.progress = progress
    try:
        # Compile before spending GPU time. No lenient fallback or oneOf coercion.
        matcher = session.matcher(schema) if setting['constrained'] and not setting['structure'] else None
        state = session.start_reasoning(prompt, budgets['reasoning'])
        row['reasoning'] = state['reasoning']
        row['reasoning_mode'] = 'native' if state['native'] else 'prompted_scratchpad'
        if not setting['structure']:
            final_ids = (state['continuation_ids'] if state['native'] else session.decision_ids(state,
                         'Now return only the complete JSON instance for the original task and schema. '
                         'Use your analysis, but do not repeat it. No explanation or Markdown fences.'))
            output, ids, finish = session.generate(final_ids, budgets['final'], matcher=matcher)
            row.update(output=output, output_ids=ids, finish_reason=finish)
            if finish != 'eos':
                raise StudyFailure('incomplete', 'Final output token limit')
        else:
            remaining = budgets['final']
            def ask(local_schema, purpose, path, partial):
                nonlocal remaining
                if remaining <= 0:
                    raise StudyFailure('incomplete', 'Aggregate filler token budget')
                if purpose == 'extra_object_keys':
                    instruction = ('Return ONLY a JSON array of EXTRA property-name strings for this object. '
                                   'The harness already inserts required keys. Do not return them. '
                                   'Return [] when no extras are needed. Do not output an object or the full instance.')
                elif purpose == 'array_length':
                    instruction = 'Return ONLY a single JSON integer: the number of items to put in this array.'
                elif purpose.endswith('_branch'):
                    instruction = 'Return ONLY a single JSON integer: the zero-based index of one listed schema branch.'
                else:
                    instruction = 'Return ONLY the JSON value at the specified path, not its enclosing object or the full instance.'
                question = ('The harness writes the complete JSON document. You fill only this one decision. '+instruction+
                            ' No explanation or Markdown fences. Reuse your earlier reasoning without repeating it.\n'+json.dumps(
                                dict(decision=purpose, path=path, partial_instance=partial, decision_schema=local_schema)))
                local_matcher = session.matcher(local_schema) if setting['constrained'] else None
                text, ids, finish = session.generate(session.decision_ids(state, question), remaining,
                                                    matcher=local_matcher, phase='control' if purpose != 'value' else 'final')
                session.calls[-1]['decision'] = dict(purpose=purpose, path=path, question=question)
                remaining -= len(ids)
                if finish != 'eos':
                    raise StudyFailure('incomplete', 'Filler aggregate final token limit')
                try:
                    return parse_json(text)
                except ValueError as exc:
                    raise StudyFailure('filler_control_failure', 'Unparseable first-attempt decision: '+str(exc)) from exc
            filler = StructureFiller(schema, ask)
            instance = filler.build()
            row.update(output=json.dumps(instance, ensure_ascii=True, separators=(',', ':')),
                       finish_reason='constructor_complete', fixed_values=filler.fixed_values,
                       parent_constraint_coverage='local constraints during filling; whole-document constraints checked only after completion')
        row.update(score(row['output'], schema))
    except StudyFailure as exc:
        row.update(status=exc.status, finish_reason=exc.status, errors=[dict(message=str(exc))])
    except Exception as exc:
        row.update(status='runtime_failure', finish_reason='exception',
                   errors=[dict(message=str(exc), traceback=traceback.format_exc())])
    finally:
        row['calls'] = session.calls
        if row['status']=='incomplete' and not row['reasoning']:
            for call in session.calls:
                if call['phase']=='reasoning' and call.get('finish_reason')=='token_limit':
                    row['reasoning']=call.get('text','')
                    row['reasoning_mode']='truncated_before_final_boundary'
        row['decisions'] = filler.decisions if filler else []
        if filler:
            row['partial_instance'] = filler.partial
        row.update(seconds=time.time()-row['started_at'],
                   generated_tokens=sum(len(c['output_ids']) for c in session.calls),
                   reasoning_tokens=sum(len(c['output_ids']) for c in session.calls if c['phase']=='reasoning'),
                   final_tokens=sum(len(c['output_ids']) for c in session.calls if c['phase']!='reasoning'))
        write(folder/'final.json', row)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=['pilot', 'full'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--reasoning-tokens', type=int, default=4096)
    ap.add_argument('--final-tokens', type=int, default=4096)
    ap.add_argument('--deadline', type=float, default=float('inf'))
    ap.add_argument('--worker-index',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--task-ids',help='Comma-separated full-batch task IDs; never used for pilot')
    args = ap.parse_args()
    tasks = json.loads((SPEC/'tasks.json').read_text())
    task_ids=args.task_ids.split(',') if args.task_ids else None
    cells = worker_grid(tasks,args.phase,args.worker_index,args.workers,task_ids)
    if args.dry_run:
        print(json.dumps(dict(phase=args.phase, cells=len(cells), models=MODELS, attention_recording=False,
                              pilot_tasks=[c['task']['task_id'] for c in cells[::4]]), indent=2))
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .schema_stress_model import HFSession
    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output/'raw'
    raw.mkdir()
    budgets = dict(reasoning=args.reasoning_tokens, final=args.final_tokens)
    manifest = dict(experiment='schema_stress', phase=args.phase, started_at=time.time(),
                    worker_index=args.worker_index,workers=args.workers,
                    batch_task_ids=task_ids or [t['task_id'] for t in tasks],
                    platform=os.environ.get('SCHEMA_STRESS_PLATFORM','vista'),
                    pod_id=os.environ.get('RUNPOD_POD_ID'),
                    job_id=os.environ.get('SLURM_JOB_ID'), planned_cells=cells, budgets=budgets,
                    attention_recording=False, attention_backend='sdpa', seed=0,
                    structure_policy='canonical required fields; conditional expansion; extra keys only for minProperties',
                    packages={k:importlib.metadata.version(k) for k in ['torch','transformers','llguidance','jsonschema']},
                    code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), *Path(__file__).parent.glob('schema_stress_*.py')]},
                    spec_root=str(SPEC), task_manifest_sha256=hashlib.sha256((SPEC/'tasks.json').read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(0), schema_policy='original schemas; format annotations not asserted',
                    compiler_options=dict(lenient=False, coerce_one_of=False, format_annotations_removed=True))
    write(args.output/'run_manifest.json', manifest)
    records = []
    for model_spec in MODELS:
        if not any(c['model']==model_spec for c in cells):
            continue
        print('STAGE load', model_spec['id'], flush=True)
        torch.manual_seed(0)
        tokenizer = AutoTokenizer.from_pretrained(model_spec['id'], revision=model_spec['revision'])
        model = AutoModelForCausalLM.from_pretrained(model_spec['id'], revision=model_spec['revision'],
                                                   dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        if model.config._attn_implementation != 'sdpa':
            raise RuntimeError('Requested SDPA backend was not selected')
        for cell in [c for c in cells if c['model']==model_spec]:
            folder = raw/cell['attempt_id']
            folder.mkdir()
            print('CASE_START', cell['attempt_id'], cell['task']['task_id'], cell['setting']['id'], flush=True)
            schema = json.loads(Path(cell['task']['schema_path']).read_text())
            session = HFSession(model, tokenizer, args.deadline)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                row = run_cell(session, cell, schema, folder, budgets)
            row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
            row['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved()
            write(folder/'final.json',row)
            records.append(dict(attempt_id=cell['attempt_id'], status=row['status'], seconds=row['seconds']))
            write(args.output/'summary.json', dict(records=records, planned=len(cells)))
            print('CASE_DONE', cell['attempt_id'], row['status'], round(row['seconds'], 2), flush=True)
            del session
            gc.collect()
            torch.cuda.empty_cache()
            if row['status']=='runtime_failure':
                raise RuntimeError('Operational case failure; preserve raw artifacts and stop')
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    manifest['finished_at'] = time.time()
    write(args.output/'run_manifest.json', manifest)
    print('STAGE done', len(records), flush=True)


if __name__ == '__main__':
    main()
