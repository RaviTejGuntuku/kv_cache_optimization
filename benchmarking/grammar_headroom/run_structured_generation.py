"""Reasoning-on structured generation cohort; measured requests run only on GPU."""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import signal
import time
import traceback

from .structured_generation_protocol import (MODELS, MODEL_REGISTRY, SOURCE,
                                              plan, rng_seed, tasks)
from .structured_generation_manual import MANUAL_VERSION, load_schema, ManualAdapter, PROGRAMS, score_manual
from .structured_generation_session import (LLGuidanceEngine, Session, StopRequest, ManualConstraintDeadEnd,
                                           XGrammarEngine, seed_phase)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=True, indent=2)+'\n')
    temp.replace(path)


def fresh_engine(template):
    engine = copy.copy(template)
    if isinstance(engine, XGrammarEngine):
        import xgrammar
        engine.matcher = xgrammar.GrammarMatcher(engine.compiled)
        engine.bits = xgrammar.allocate_token_bitmask(1, engine.bits.shape[-1]*32)
    elif isinstance(engine, LLGuidanceEngine):
        import llguidance
        engine.matcher = llguidance.LLMatcher(engine.info, engine.grammar)
    return engine


def build_engine(system, schema, tokenizer, model, session, template=None, *, task_id):
    if system == 'lmql':
        return ManualAdapter(task_id, tokenizer, session, template)
    if template is not None:
        return fresh_engine(template)
    if system == 'xgrammar':
        return XGrammarEngine(schema, tokenizer, model.config.vocab_size, session.eos)
    if system == 'llguidance':
        return LLGuidanceEngine(schema, tokenizer, model.config.vocab_size, session.eos, relaxed=False)
    return None


def run_request(model, tokenizer, cell, task, cache, *, reasoning_budget, final_budget,
                service=None, task_input=None):
    import torch
    system = cell['system']
    row = dict(**cell, task=task, calls=[], decisions=[], output='', status=None,
               timings={}, work={}, reasoning={}, normalization_version=MANUAL_VERSION,
               node=os.uname().nodename, gpu=torch.cuda.get_device_name(), effective_generation_config=None)
    session = Session(model, tokenizer, cell['model'], time.monotonic()+600,
                      instrument=service is not None)
    if service is not None:
        session.config.update(do_sample=True, temperature=.6, top_p=.95, top_k=20, min_p=None)
    cache_key = (cell['model'], cell['task_id'], system)
    if cell['phase']=='warm' and cache_key not in cache:
        warm_start = time.monotonic()
        _, warm_schema, _ = load_schema(task)
        try:
            cache[cache_key] = build_engine(system, warm_schema, tokenizer, model, session, task_id=cell['task_id'])
        except StopRequest as error:
            cache[cache_key] = error
        row['warm_precompile_seconds'] = time.monotonic()-warm_start
        session.deadline = time.monotonic()+600
    session.sync()
    start = time.monotonic()
    model.config.use_cache = True
    torch.cuda.reset_peak_memory_stats()
    engine = None

    def deadline(*_):
        raise StopRequest('incomplete', 'request_deadline')

    previous_handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(600)
    active_phase = 'T_setup'
    phase_start = start
    try:
        a = time.monotonic()
        original, normalized, edits = task_input if task_input is not None else load_schema(task)
        row.update(schema=original, normalized_schema=normalized, normalization_edits=edits,
                   effective_generation_config=session.config)
        row['timings']['representation_load'] = time.monotonic()-a
        row['prompt'] = ('Produce one JSON instance that validates against the following schema. '
                         'Any valid instance is acceptable. Reason about its requirements before answering. '
                         'Return only the JSON instance as your final answer.\nSchema:\n'+json.dumps(original))
        a = time.monotonic()
        hit = cell['phase']=='warm' and cache_key in cache
        row['cache_hit'] = hit
        if hit and isinstance(cache[cache_key], StopRequest):
            raise cache[cache_key]
        if service is not None and system == 'xgrammar':
            import xgrammar
            compiler = xgrammar.GrammarCompiler(service['xgrammar'], max_threads=8, cache_enabled=False)
            engine = XGrammarEngine(normalized, tokenizer, model.config.vocab_size, session.eos, compiler=compiler)
        elif service is not None and system == 'llguidance':
            engine = LLGuidanceEngine(normalized, tokenizer, model.config.vocab_size, session.eos,
                                     relaxed=False, info=service['llguidance'])
        else:
            engine = build_engine(system, normalized, tokenizer, model, session, cache.get(cache_key) if hit else None,
                                  task_id=cell['task_id'])
        if engine is not None:
            row['compiler_warnings'] = getattr(engine, 'warnings', [])
            if not hit:
                row['timings'].update(getattr(engine, 'timings', {}))
            cache[cache_key] = engine
            if system=='lmql':
                row['backend_representation']=dict(query=engine.query_source,patterns=engine.patterns,
                    program_sha256=engine.program_sha256, patterns_sha256=engine.patterns_sha256,
                    representation='handwritten LMQL program and handwritten constant map; no schema compiler',
                    lmql_commit='fc8edd4457dc5a5e4e595302166bec797582bf53')
        row['timings']['backend_setup_compile'] = time.monotonic()-a
        row['timings']['T_setup'] = time.monotonic()-start
        seed_phase(rng_seed(cell['model'], cell['task_id'], cell['seed'], 'reasoning'))
        a = time.monotonic()
        active_phase, phase_start = 'T_reason', a
        row['reasoning'] = session.reason(row['prompt'], reasoning_budget)
        session.sync()
        row['timings']['T_reason'] = time.monotonic()-a
        seed_phase(rng_seed(cell['model'], cell['task_id'], cell['seed'], 'final'))
        a = time.monotonic()
        active_phase, phase_start = 'T_final', a
        if system == 'lmql':
            # Native SDK calls prefill their own prefix; the reasoning KV is unused.
            session.cache, session.logits = None, None
            row['output'], extra = engine.generate(session, row['reasoning'], final_budget)
            row['work'].update(extra)
        else:
            call = session.generate(row['reasoning']['final_ids'], final_budget, phase='final', engine=engine)
            output_ids = call['output_ids']
            row['output'] = tokenizer.decode(output_ids[:-1] if output_ids and output_ids[-1] in session.eos else output_ids,
                                              skip_special_tokens=False)
            if call['finish_reason'] != 'eos':
                raise StopRequest('incomplete', 'final_token_budget')
        session.sync()
        row['timings']['T_final'] = time.monotonic()-a
    except ManualConstraintDeadEnd as error:
        row.update(status=error.status, stop_reason=str(error),
                   errors=[dict(kind='completed_value_constraint', validator=error.validator,
                                path=error.path, message=str(error))])
    except StopRequest as error:
        row.update(status=error.status, stop_reason=str(error))
        if service is not None and active_phase == 'T_setup':
            row['timings']['backend_setup_compile'] = time.monotonic()-a
    except json.JSONDecodeError as error:
        if system!='lmql' or active_phase!='T_final':
            raise
        row.update(status='constraint_failure', stop_reason='LMQL produced malformed JSON in a value or program result',
                   errors=[dict(kind='completed_value_constraint', validator='json_syntax',
                                path=[], message=str(error))])
    except (ValueError, RuntimeError) as error:
        # Backend-specific adapters must explicitly identify native rejections;
        # arbitrary integration errors must not masquerade as schema noncoverage.
        row.update(status='runtime_failure', stop_reason=str(error), traceback=traceback.format_exc())
    except Exception as error:
        row.update(status='runtime_failure', stop_reason=str(error), traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        session.sync()
        row['timings'].setdefault(active_phase, time.monotonic()-phase_start)
        for phase in ['T_setup','T_reason','T_final']:
            row['timings'].setdefault(phase, 0.)
        row['timings']['T_request'] = time.monotonic()-start
        row['calls'] = session.calls
        row['work'].update(getattr(session,'lmql_work',{}))
        row['work'].update(session.counters)
        if service is not None:
            row['timings']['instrumented_components'] = session.measured_components()
            row['timings']['prefill_wall_seconds'] = sum(c.get('prefill_wall_seconds',0.) for c in session.calls)
            row['timings']['decode_wall_seconds'] = sum(c.get('decode_wall_seconds',0.) for c in session.calls)
        if not row['reasoning'] and session.calls:
            c = next((c for c in session.calls if c['phase']=='reasoning'), None)
            if c:
                row['reasoning'] = dict(text=c.get('text', tokenizer.decode(c['output_ids'], skip_special_tokens=False)),
                                        output_ids=c['output_ids'], mode='incomplete')
        if system=='lmql' and not row['output']:
            row['output'] = getattr(session, 'lmql_partial_output', '')
        elif not row['output'] and session.calls and session.calls[-1]['phase']=='final':
            c = session.calls[-1]
            row['output'] = c.get('text', tokenizer.decode(c['output_ids'], skip_special_tokens=False))
        row['work'].update(reasoning_generated=sum(len(c['output_ids']) for c in session.calls if c['phase']=='reasoning'),
                           final_generated=sum(len(c['output_ids']) for c in session.calls if c['phase']!='reasoning'))
        row['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
        row['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
    a = time.monotonic()
    if row['status'] is None:
        row.update(score_manual(row['output'], row['schema']))
    elif row['status']=='constraint_failure':
        row['terminal_output_score'] = score_manual(row['output'], row['schema'])
    row['timings']['T_validate'] = time.monotonic()-a
    row['timings']['T_verified'] = row['timings']['T_request']+row['timings']['T_validate']
    row['document_bytes'] = len(row['output'].encode())
    row['document_tokens'] = len(tokenizer.encode(row['output'], add_special_tokens=False))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['pilot','primary','warm','full'], required=True)
    parser.add_argument('--platform', choices=['vista','runpod'], default='vista')
    parser.add_argument('--session-deadline', type=int)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--task-ids')
    parser.add_argument('--model-ids')
    parser.add_argument('--systems')
    parser.add_argument('--seeds')
    parser.add_argument('--integration-smoke', action='store_true')
    parser.add_argument('--pilot-warm', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--reasoning-budget', type=int, default=4096)
    parser.add_argument('--final-budget', type=int, default=4096)
    args = parser.parse_args()
    selected_models = MODELS
    if args.model_ids:
        wanted = set(args.model_ids.split(','))
        selected_models = tuple(m for m in MODEL_REGISTRY if m[0] in wanted)
        if wanted-{m[0] for m in selected_models}:
            parser.error('Unknown model requested')
    cells = ([*plan('primary', selected_models), *plan('warm', selected_models)]
             if args.phase=='full' else plan(args.phase, selected_models))
    if args.pilot_warm:
        if args.phase!='pilot':
            parser.error('--pilot-warm requires --phase pilot')
        cells += [c for c in plan('warm', selected_models) if c['task_id']=='benchmark-stress-35']
    if args.task_ids:
        selected = set(args.task_ids.split(','))
        cells = [c for c in cells if c['task_id'] in selected]
    for argument, key in [(args.model_ids, 'model'), (args.systems, 'system'), (args.seeds, 'seed')]:
        if argument:
            requested = set(argument.split(','))
            available = {str(c[key]) for c in cells}
            if requested-available:
                parser.error('Unknown '+key+': '+str(sorted(requested-available)))
            cells = [c for c in cells if str(c[key]) in requested]
    # Whole model/schema/seed blocks remain on one worker, preserving paired timing.
    selected_tasks = list(dict.fromkeys(c['task_id'] for c in cells))
    positions = {task:i for i,task in enumerate(selected_tasks)}
    model_positions = {model:i for i,(model,_) in enumerate(selected_models)}
    all_blocks = list(dict.fromkeys((c['model'], c['task_id'], c['seed']) for c in cells))
    assigned = {b for b in all_blocks if (positions[b[1]]+model_positions[b[0]]) % args.workers == args.worker_index}
    cohort_cells = cells
    cells = [c for c in cells if (c['model'],c['task_id'],c['seed']) in assigned]
    if args.dry_run:
        print(json.dumps(dict(phase=args.phase, planned=len(cells), cells=cells), indent=2))
        return
    hold = Path(__file__).resolve().parents[2] / 'experiments/specs/structured_generation_headroom/manual/GPU_HOLD.md'
    if hold.exists():
        raise RuntimeError('GPU execution is on hold: handwritten study inputs are not ready; the superseded automatic frontend must not run. See '+str(hold))
    task_map = {t['task_id']:t for t in tasks()}
    for cell in cells:
        load_schema(task_map[cell['task_id']])
        if cell['system']=='lmql':
            for suffix in ['.lmql','.patterns.json']:
                if not (PROGRAMS/(cell['task_id']+suffix)).exists():
                    raise RuntimeError('Handwritten inputs not prepared: '+cell['task_id']+suffix)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Measured generation requires a GPU allocation')
    if args.platform=='vista' and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Vista measurements require a Slurm allocation')
    if args.platform=='runpod' and (not os.environ.get('RUNPOD_POD_ID') or
                                    not args.session_deadline or args.session_deadline<=time.time()):
        raise RuntimeError('RunPod measurements require pod identity and an approved future session deadline')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(experiment='structured_generation_headroom', phase=args.phase,
                    purpose='integration_smoke' if args.integration_smoke else 'study',
                    planned_cells=cells, cohort_cells=cohort_cells,
                    platform=args.platform, job_id=os.environ.get('SLURM_JOB_ID'),
                    pod_id=os.environ.get('RUNPOD_POD_ID'), session_deadline=args.session_deadline,
                    started_at=time.time(), normalization_version=MANUAL_VERSION,
                    source_manifest_sha256=hashlib.sha256((SOURCE/'tasks.json').read_bytes()).hexdigest(),
                    score_profile='original-schema; strict JSON; single enclosing Markdown fence ignored',
                    budgets=dict(reasoning=args.reasoning_budget, final=args.final_budget),
                    worker_index=args.worker_index, workers=args.workers,
                    packages={p:importlib.metadata.version(p) for p in
                              ['torch','transformers','xgrammar','llguidance','jsonschema']+
                              (['lmql'] if any(c['system']=='lmql' for c in cells) else [])},
                    code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for pattern in ['*structured_generation*.py','manual_lmql*.py']
                                 for p in Path(__file__).parent.glob(pattern)},
                    representation_hashes={str(p.relative_to(PROGRAMS.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [*PROGRAMS.glob('*.lmql'), *PROGRAMS.glob('*.patterns.json'),
                                  *(PROGRAMS.parent/'shared').glob('*.schema.json'), PROGRAMS.parent/'schema_rewrites.json']})
    cpu_text=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    manifest['hardware']=dict(gpu=torch.cuda.get_device_name(),
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        cpu_model=next((s.split(':',1)[1].strip() for s in cpu_text.splitlines() if s.startswith('model name')),platform.processor()),
        logical_cpus=os.cpu_count(),torch_cpu_threads=torch.get_num_threads(),
        omp_threads=os.environ.get('OMP_NUM_THREADS'),cuda=torch.version.cuda,
        attention_backend='sdpa',weight_dtype='bfloat16')
    manifest['model_loading']={}
    write(args.output/'run_manifest.json', manifest)
    write(args.output/'input_snapshot.json', dict(
        implementation={name:(Path(__file__).parent/name).read_text() for name in manifest['code_hashes']},
        manual_inputs={name:(PROGRAMS.parent/name).read_text() for name in manifest['representation_hashes']}))
    for model_id, revision in selected_models:
        own = [c for c in cells if c['model']==model_id]
        if not own:
            continue
        print('STAGE load', model_id, flush=True)
        load_started=time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                    dtype=torch.bfloat16, attn_implementation='sdpa',
                    low_cpu_mem_usage=True, device_map={'':'cuda:0'}).eval()
        if model.config._attn_implementation != 'sdpa':
            raise RuntimeError('SDPA backend not selected')
        torch.cuda.synchronize()
        manifest['model_loading'][model_id]=dict(seconds=time.monotonic()-load_started)
        write(args.output/'run_manifest.json',manifest)
        cache = {}
        # Warm kernels on an unrelated, unscored input before request measurements.
        model(input_ids=torch.tensor([[tokenizer.bos_token_id or 1]], device='cuda'), use_cache=False)
        torch.cuda.synchronize()
        for cell in own:
            if args.session_deadline and time.time()+605>=args.session_deadline:
                raise RuntimeError('Insufficient approved session time for another bounded request; partial raw data preserved')
            print('CASE_START',cell['attempt_id'],cell['task_id'],cell['system'],flush=True)
            row = run_request(model, tokenizer, cell, task_map[cell['task_id']], cache,
                              reasoning_budget=args.reasoning_budget, final_budget=args.final_budget)
            write(args.output/'raw'/cell['attempt_id']/'final.json', row)
            print('CASE_DONE',cell['attempt_id'],row['status'],round(row['timings']['T_request'],2),flush=True)
            if row['status']=='runtime_failure':
                raise RuntimeError('Integration failure; preserved raw record, stopping before scaling')
        del cache, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    manifest['finished_at'] = time.time()
    write(args.output/'run_manifest.json', manifest)


if __name__ == '__main__':
    main()
