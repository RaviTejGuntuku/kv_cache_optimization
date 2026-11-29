"""Immutable first-attempt replay of frozen headroom44 under explicit Draft2020-12.

One visible GPU/model per process. --tasks selects primary cells (not extra pilot
attempts). Resume skips completed and interrupted-started cells; it never retries.
The original Session implementation is loaded verbatim from the sealed snapshot.
"""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import traceback
import types

MODEL_REGISTRY = (
    ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
    ('Qwen/Qwen3-14B', '40c069824f4251a91eefaf281ebe4c544efd3e18'),
    ('mistralai/Mistral-7B-Instruct-v0.3', 'c170c708c41dac9275d15a8fff4eca08d52bab71'),
    ('mistralai/Mistral-Small-24B-Instruct-2501', '9527884be6e5616bdd54de542f9ae13384489724'),
)
SYSTEMS = ('unconstrained', 'xgrammar', 'xgrammar_any_order', 'llguidance', 'ours')
SNAPSHOT = Path('experiments/results/20261112T203524Z__structured_generation_headroom_full/input_snapshot.json')
SNAPSHOT_SHA256 = '5eb645a425309b717d0f7adcf7f2117134c67253b72a5d67ae194e7f7eeecfbc'
MANIFEST = Path('experiments/specs/headroom44_202012/tasks.json')
DIALECT = 'https://json-schema.org/draft/2020-12/schema'
BUDGETS = dict(reasoning=4096, final=4096, request_seconds=600)
STEM = ('Produce one JSON instance that validates against the following schema. '
        'Any valid instance is acceptable. Reason about its requirements before answering. '
        'Return only the JSON instance as your final answer.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()


def rng_seed(model, task, seed, phase):
    return int(digest([model, task, seed, phase])[:16], 16) % (2**63-1)


def write_immutable(path, value):
    from implementation.run_semantic_tasks import exact_json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as handle:
            handle.write(exact_json(value) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def frozen_module(source, name):
    module = types.ModuleType(name)
    module.__file__ = '<sealed-headroom-snapshot>/' + name + '.py'
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


def force_dialect(schema, schema_nodes):
    result = copy.deepcopy(schema)
    edits = []
    for node, path in schema_nodes(result):
        if not path or '$schema' in node:
            before = node.get('$schema')
            if before != DIALECT:
                edits.append(dict(path=path + ['$schema'], before=before, after=DIALECT))
                node['$schema'] = DIALECT
    return result, edits


def load_inputs(snapshot_path=SNAPSHOT, manifest_path=MANIFEST):
    snapshot_bytes, manifest_bytes = snapshot_path.read_bytes(), manifest_path.read_bytes()
    snapshot_hash = hashlib.sha256(snapshot_bytes).hexdigest()
    if snapshot_hash != SNAPSHOT_SHA256:
        raise ValueError('Frozen input snapshot identity changed')
    snapshot, manifest = json.loads(snapshot_bytes), json.loads(manifest_bytes)
    protocol = frozen_module(snapshot['implementation']['structured_generation_protocol.py'], 'frozen_protocol')
    if tuple(protocol.MODEL_REGISTRY) != MODEL_REGISTRY:
        raise ValueError('Frozen model revisions differ')
    tasks = manifest['tasks']
    if len(tasks) != 44 or len({t['id'] for t in tasks}) != 44:
        raise ValueError('Expected44unique effective-schema tasks')
    if {t['id'] for t in tasks} != set(snapshot['original_schemas']):
        raise ValueError('Original/effective task sets differ')
    representations = {}
    for task in tasks:
        identity = task['id']
        expected = hashlib.sha256(json.dumps(task['schema'], sort_keys=True).encode()).hexdigest()
        if expected != task['schema_sha256']:
            raise ValueError('Effective schema hash changed: ' + identity)
        original = snapshot['original_schemas'][identity]
        effective, source_edits = force_dialect(original, protocol.schema_nodes)
        if effective != task['schema']:
            raise ValueError('Effective schema differs beyond dialect override: ' + identity)
        backend_original = snapshot['backend_schemas'][identity]
        backend, backend_edits = force_dialect(backend_original, protocol.schema_nodes)
        representations[identity] = dict(original_schema=original, effective_schema=effective,
            frozen_backend_schema=backend_original, backend_schema=backend,
            dialect_overrides=source_edits, backend_dialect_overrides=backend_edits,
            original_schema_sha256=digest(original), backend_schema_sha256=digest(backend))
    return snapshot, manifest, representations, dict(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        frozen_snapshot_sha256=snapshot_hash,
        frozen_session_sha256=hashlib.sha256(snapshot['implementation']['session.py'].encode()).hexdigest())


def plan(manifest, model, hashes, selected_tasks=None, selected_systems=None, phase='primary'):
    revisions = dict(MODEL_REGISTRY)
    if model not in revisions:
        raise ValueError('Unknown pinned model')
    known = {task['id'] for task in manifest['tasks']}
    if selected_tasks is not None and set(selected_tasks) - known:
        raise ValueError('Unknown selected tasks')
    result = []
    for task in manifest['tasks']:
        if selected_tasks is not None and task['id'] not in selected_tasks:
            continue
        offset = int(digest([model, task['id']])[:8], 16) % len(SYSTEMS)
        for order in range(len(SYSTEMS)):
            system = SYSTEMS[(offset+order) % len(SYSTEMS)]
            if selected_systems is not None and system not in selected_systems:
                continue
            identity = dict(model=model, revision=revisions[model], task_id=task['id'],
                            system=system, phase=phase, seed=0)
            attempt = digest(['headroom44-draft2020-replay-v1', hashes['manifest_sha256'], identity])[:24]
            result.append(dict(identity, order=order, attempt_id=attempt, schema_sha256=task['schema_sha256'], **hashes))
    return result


def attempt_state(root, cell):
    for folder, state in [('attempts', 'completed'), ('started', 'interrupted_unmeasured')]:
        path = root / folder / (cell['attempt_id'] + '.json')
        if path.exists():
            stored = json.loads(path.read_text())
            for key in ('attempt_id', 'model', 'revision', 'task_id', 'system', 'manifest_sha256', 'schema_sha256'):
                if stored.get(key) != cell[key]:
                    raise ValueError('Existing attempt identity mismatch: ' + str(path))
            return state
    return 'pending'


def prompt_for(schema):
    return STEM + '\nSchema:\n' + json.dumps(schema)


class AnyOrderCompiler:
    """Override only the frozen engine's any_order flag, preserving its code path."""
    def __init__(self, compiler, any_order):
        self.compiler, self.any_order = compiler, any_order

    def compile_json_schema(self, schema, **kwargs):
        kwargs['any_order'] = self.any_order
        return self.compiler.compile_json_schema(schema, **kwargs)


def parse_output(text):
    from implementation.run_semantic_tasks import parse_json
    cleaned = text.strip()
    if cleaned.startswith('```') and cleaned.endswith('```'):
        first = cleaned.find('\n')
        if first >= 0 and cleaned[:first].strip().lower() in ('```', '```json'):
            cleaned = cleaned[first+1:-3].strip()
    return parse_json(cleaned)


def score_output(text, schema):
    from implementation.schema_validation import validator_for
    try:
        value = parse_output(text)
    except (ValueError, TypeError) as error:
        return dict(schema_valid=False, errors=[dict(kind='json_syntax', message=str(error))])
    errors = list(validator_for(schema).iter_errors(value))
    return dict(schema_valid=not errors, value=value,
                errors=[dict(kind='schema_assertion', validator=e.validator, path=list(e.absolute_path),
                             schema_path=list(e.absolute_schema_path), message=e.message) for e in errors])


def run_attempt(model, tokenizer, cell, representations, session_module, service, vocabulary):
    import torch
    import xgrammar
    from implementation.headroom_replay_ours import prepare_ours, generate_ours
    from implementation.live_comparison import HoleMasks
    config = cell.get('experiment_config', {})
    answer_budget = config.get('answer_tokens', BUDGETS['final'])
    reasoning_budget = config.get('reasoning_tokens', BUDGETS['reasoning'])
    request_seconds = config.get('request_seconds', BUDGETS['request_seconds'])
    if request_seconds is None:
        remaining_seconds = max(0., config['allocation_deadline_epoch'] - time.time())
    else:
        remaining_seconds = request_seconds
    prompt_interface = config.get('hole_prompt_interface', 'full')
    sequential = cell['system'] == 'ours' and prompt_interface == 'sequential-holes-v1'
    strict_completion = cell['system'] == 'ours' and config.get('strict_completion', False)
    if strict_completion and not sequential:
        raise ValueError('Strict completion requires sequential-holes-v1')
    if strict_completion:
        answer_budget = None
    reasoning_enabled = config.get('reasoning_enabled', not sequential)
    if not reasoning_enabled:
        reasoning_budget = 0
    session_class = session_module.Session
    if answer_budget is None or (reasoning_enabled and reasoning_budget is None):
        from implementation.unlimited_session import unlimited_session_class
        session_class = unlimited_session_class(session_module)
    session = session_class(model, tokenizer, cell['model'], time.monotonic()+remaining_seconds, instrument=True)
    session.config.update(do_sample=True, temperature=.6, top_p=.95, top_k=20, min_p=None)
    session.sync()
    started = time.monotonic()
    session.deadline = started + remaining_seconds
    torch.cuda.reset_peak_memory_stats()
    row = dict(cell, **representations, budgets=dict(BUDGETS, final=answer_budget, reasoning=reasoning_budget, request_seconds=request_seconds), effective_generation_config=session.config,
               prompt=prompt_for(representations['effective_schema']), output='', status=None,
               timings={}, reasoning={}, schema_cache='fresh; tokenizer metadata shared', active_phase='T_setup')
    engine = holes = None
    phase_start = started
    previous = signal.getsignal(signal.SIGALRM)
    def deadline(*_):
        raise session_module.StopRequest('incomplete', 'allocation_walltime' if request_seconds is None else 'request_deadline')
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.001, remaining_seconds))
    try:
        if cell['system'] == 'ours':
            task = ('Construct any instance satisfying the reference schema.' if sequential else row['prompt'])
            task = config.get('task', task)
            if strict_completion:
                from implementation.sequential_run import prepare_strict_source
                prepared = prepare_strict_source(representations['effective_schema'], task, cell['task_id'])
            else:
                prepared = prepare_ours(representations['effective_schema'], task, cell['task_id'])
            if sequential:
                from implementation.sequential_prompt import initial_context
                prepared['case']['source'] = config.get('source', '')
                row['prompt'] = initial_context(prepared['case'])
            row['our_compile_result'] = {k: v for k, v in prepared['compiled'].items() if k != 'artifact'}
            row['timings']['compiler'] = prepared['compile_seconds']
            if prepared['compiled']['status'] != 'compiled':
                code = prepared['compiled'].get('code', 'UNKNOWN_COMPILER_FAILURE')
                status = 'unsupported_schema' if code in ('UNSUPPORTED_COMBINATION', 'UNSUPPORTED_KEYWORD', 'CONSTRUCTION_UNAVAILABLE', 'UNSUPPORTED_DIALECT', 'UNSUPPORTED_REGEX', 'UNSUPPORTED_FEATURE', 'MISSING_DEPENDENCY', 'COMPLETION_UNCERTIFIED') else 'schema_failure'
                if code in ('INTERNAL_ERROR', 'INVALID_REQUEST', 'UNKNOWN_COMPILER_FAILURE'):
                    status = 'runtime_failure'
                row['compiler_error_code'] = code
                raise session_module.StopRequest(status, str(prepared['compiled']))
            holes = HoleMasks(vocabulary, tokenizer, model.config.vocab_size, max_value_bytes=32768)
            if not strict_completion:
                holes.prewarm()
        elif cell['system'].startswith('xgrammar'):
            compiler = xgrammar.GrammarCompiler(service['xgrammar'], max_threads=8, cache_enabled=False)
            proxy = AnyOrderCompiler(compiler, cell['system'] == 'xgrammar_any_order')
            engine = session_module.XGrammarEngine(representations['backend_schema'], tokenizer,
                model.config.vocab_size, session.eos, compiler=proxy)
        elif cell['system'] == 'llguidance':
            engine = session_module.LLGuidanceEngine(representations['backend_schema'], tokenizer,
                model.config.vocab_size, session.eos, relaxed=False, info=service['llguidance'])
        if engine is not None:
            row['compiler_warnings'] = engine.warnings
            row['timings'].update(engine.timings)
        row['timings']['T_setup'] = time.monotonic() - started
        session_module.seed_phase(rng_seed(cell['model'], cell['task_id'], cell['seed'], 'reasoning'))
        row['active_phase'], phase_start = 'T_reason', time.monotonic()
        if sequential:
            row['reasoning'] = dict(text='', skipped=True, policy='per-hole' if reasoning_enabled else 'disabled')
        elif reasoning_enabled:
            row['reasoning'] = session.reason(row['prompt'], reasoning_budget)
        else:
            ids = tokenizer.apply_chat_template([dict(role='user', content=row['prompt'])],
                tokenize=True, add_generation_prompt=True, enable_thinking=False,
                date_string='09 Nov 2026')
            row['reasoning'] = dict(text='', skipped=True, policy='disabled', final_ids=ids)
        row['reasoning_enabled'] = reasoning_enabled
        session.sync()
        row['timings']['T_reason'] = time.monotonic() - phase_start
        session_module.seed_phase(rng_seed(cell['model'], cell['task_id'], cell['seed'], 'final'))
        row['active_phase'], phase_start = 'T_final', time.monotonic()
        if cell['system'] == 'ours':
            if sequential:
                from implementation.sequential_holes import generate_sequential
                generated = generate_sequential(session, prepared, holes, final_budget=answer_budget,
                    mask_mode=config.get('mask_mode', 2), measure_mass=config.get('measure_mass', True),
                    strict=strict_completion, reasoning=reasoning_enabled, reasoning_budget=reasoning_budget if reasoning_enabled else None)
                row['conversation'] = generated.get('messages', [])
                row['mask_metrics'] = generated.get('mask_metrics', {})
                row['mask_mode'] = config.get('mask_mode', 2)
                row['protocol'] = 'sequential-holes-v1'
                if strict_completion:
                    row['strict_completion'] = True
                    row['completion_manifest'] = generated.get('completion_manifest')
                    row['completion_guarantee'] = generated.get('completion_guarantee')
            else:
                generated = generate_ours(session, prepared, holes, row['reasoning'],
                                          final_budget=answer_budget, prompt_interface=prompt_interface)
            row['our_result'], row['trace'], row['output'] = generated['result'], generated['trace'], generated['output']
            if generated['result']['status'] != 'success':
                code = generated['result'].get('code', 'runtime_failure')
                status = 'incomplete' if 'LIMIT' in code or 'BUDGET' in code else 'runtime_failure'
                if generated['result'].get('phase') == 'strict_preparation':
                    status = 'unsupported_schema' if code == 'COMPLETION_UNCERTIFIED' else 'schema_failure'
                raise session_module.StopRequest(status, code)
        else:
            call = session.generate(row['reasoning']['final_ids'], answer_budget, phase='final', engine=engine)
            ids = call['output_ids']
            row['output'] = tokenizer.decode(ids[:-1] if ids and ids[-1] in session.eos else ids, skip_special_tokens=False)
            if call['finish_reason'] != 'eos':
                raise session_module.StopRequest('incomplete', 'final_token_budget')
        session.sync()
        row['timings']['T_final'] = time.monotonic() - phase_start
        row['status'] = 'success'
    except session_module.StopRequest as error:
        row.update(status=error.status, stop_reason=str(error))
    except Exception as error:
        row.update(status='runtime_failure', stop_reason=str(error), traceback=traceback.format_exc())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        session.sync()
        row['timings'].setdefault(row['active_phase'], time.monotonic()-phase_start)
        for phase in ('T_setup', 'T_reason', 'T_final'):
            row['timings'].setdefault(phase, 0.)
        row['timings']['T_request'] = time.monotonic()-started
        row.update(calls=session.calls, work=session.counters,
                   reasoning_tokens=sum(len(c['output_ids']) for c in session.calls if c['phase']=='reasoning'),
                   final_tokens=sum(len(c['output_ids']) for c in session.calls if c['phase']=='final'))
        row['timings']['instrumented_components'] = session.measured_components()
        row['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
        if holes is not None:
            holes.close()
    if row['status'] == 'success':
        validation_start = time.monotonic()
        try:
            row.update(score_output(row['output'], representations['effective_schema']))
        except Exception as error:
            row.update(status='validator_error', schema_valid=None,
                       stop_reason=str(error), validation_traceback=traceback.format_exc())
        row['timings']['T_validate'] = time.monotonic()-validation_start
    else:
        row['schema_valid'] = None
        if session.calls and session.calls[-1]['phase'] == 'final':
            row['partial_output'] = session.calls[-1].get('text', tokenizer.decode(session.calls[-1]['output_ids'], skip_special_tokens=False))
    row['timings']['T_verified'] = row['timings']['T_request'] + row['timings'].get('T_validate', 0.)
    row['document_bytes'] = len(row['output'].encode())
    row['document_tokens'] = len(tokenizer.encode(row['output'], add_special_tokens=False))
    return row


def export_vocabulary(info, tokenizer, eos, path):
    """Use XGrammar's exact decoded raw bytes, including SentencePiece fallback."""
    primary = tokenizer.eos_token_id if tokenizer.eos_token_id in eos else min(eos)
    special = set(info.special_token_ids) | set(info.stop_token_ids) | set(eos)
    vocabulary = [list(token) if i not in special else [] for i, token in enumerate(info.decoded_vocab)]
    value = dict(vocabulary=vocabulary, eos_id=primary,
                 source='XGrammar TokenizerInfo.decoded_vocab; non-primary special/stop tokens disabled',
                 tokenizer_metadata=info.dump_metadata())
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Vocabulary differs from prior model run')
    else:
        write_immutable(path, value)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=[m for m, _ in MODEL_REGISTRY])
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--systems', nargs='+', choices=SYSTEMS)
    parser.add_argument('--phase', choices=['primary', 'post_fix'], default='primary')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, default=SNAPSHOT)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--experiment-id', help='Named prompt/budget ablation; requires a separate output ledger')
    parser.add_argument('--final-budget', type=int, choices=[4096, 8192, 16384], default=4096)
    parser.add_argument('--hole-prompt-interface', choices=['full', 'concise-v1', 'sequential-holes-v1'], default='full')
    parser.add_argument('--mask-mode', type=int, choices=[0, 1, 2], default=2,
                        help='Sequential holes: 0 unmasked, 1 syntax/type, 2 full domain')
    parser.add_argument('--strict-completion', action='store_true',
                        help='Opt into AOT mask preparation and independent certified hole allowances')
    parser.add_argument('--reasoning', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--reasoning-tokens', type=int, default=None)
    parser.add_argument('--no-mask-mass', action='store_true', help='Disable mass instrumentation for timing runs')
    parser.add_argument('--continue-known-exclusion-error', action='store_true',
                        help='Preserve diagnosed exclusion-mask failures and continue unattempted cells')
    parser.add_argument('--session-deadline', type=float, help='Unix deadline; reserve605seconds before starting another request')
    args = parser.parse_args()
    snapshot, manifest, representations, hashes = load_inputs(args.snapshot, args.manifest)
    cells = plan(manifest, args.model, hashes, args.tasks, args.systems, args.phase)
    from implementation.headroom_ablation import configure_cells, check_output_ledger
    cells = configure_cells(cells, args.experiment_id, args.final_budget, args.hole_prompt_interface,
                            mask_mode=args.mask_mode, measure_mass=not args.no_mask_mass,
                            strict_completion=args.strict_completion, reasoning=args.reasoning,
                            reasoning_tokens=args.reasoning_tokens)
    check_output_ledger(args.output, args.experiment_id, hashes, create=not args.dry_run,
                        reasoning=args.reasoning, reasoning_tokens=args.reasoning_tokens)
    states = {cell['attempt_id']: attempt_state(args.output, cell) for cell in cells}
    if args.dry_run:
        print(json.dumps(dict(planned=len(cells), states=states, cells=cells), indent=2))
        return
    pending = [cell for cell in cells if states[cell['attempt_id']] == 'pending']
    print('RESUME', json.dumps(dict(pending=len(pending), completed=list(states.values()).count('completed'),
                                  interrupted_unmeasured=list(states.values()).count('interrupted_unmeasured'))), flush=True)
    if not pending:
        return
    import torch
    import xgrammar
    import llguidance.hf
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Requires exactly one visible authorized GPU per model process')
    torch.set_num_threads(8)
    session_module = frozen_module(snapshot['implementation']['session.py'], 'frozen_session')
    revision = dict(MODEL_REGISTRY)[args.model]
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.bfloat16,
        attn_implementation='sdpa', low_cpu_mem_usage=True, device_map={'': 'cuda:0'}).eval()
    if model.dtype != torch.bfloat16 or model.config._attn_implementation != 'sdpa':
        raise RuntimeError('Model dtype/attention backend differs from frozen configuration')
    model.config.use_cache = True
    torch.cuda.synchronize()
    load_seconds = time.monotonic()-started
    service_start = time.monotonic()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    service = dict(xgrammar=xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size,
                            stop_token_ids=sorted(eos)),
                   llguidance=llguidance.hf.from_tokenizer(tokenizer, n_vocab=model.config.vocab_size))
    slug = args.model.replace('/', '--')
    vocabulary = args.output / 'vocabularies' / (slug + '.json')
    vocabulary_hash = export_vocabulary(service['xgrammar'], tokenizer, eos, vocabulary)
    warm_schema = dict(type='object', properties=dict(warmup=dict(type='boolean')), required=['warmup'])
    compiler = xgrammar.GrammarCompiler(service['xgrammar'], max_threads=8, cache_enabled=False)
    warm_engines = [session_module.XGrammarEngine(warm_schema, tokenizer, model.config.vocab_size, eos, compiler=compiler),
                    session_module.LLGuidanceEngine(warm_schema, tokenizer, model.config.vocab_size, eos, relaxed=False, info=service['llguidance'])]
    for engine in warm_engines:
        engine.mask(torch.zeros(model.config.vocab_size, device='cuda', dtype=torch.float32))
    del warm_engines, compiler, engine
    with torch.inference_mode():
        model(input_ids=torch.tensor([[tokenizer.bos_token_id or 1]], device='cuda'), use_cache=False)
    torch.cuda.synchronize()
    from implementation.run_semantic_tasks import COMPILER, RUNTIME
    code_paths = [Path(__file__), Path(__file__).with_name('headroom_replay_ours.py'),
                  Path(__file__).with_name('live_comparison.py'), Path(__file__).with_name('schema_validation.py'),
                  Path(__file__).with_name('headroom_ablation.py')]
    if args.hole_prompt_interface == 'concise-v1':
        code_paths.append(Path(__file__).with_name('concise_hole_prompt.py'))
    if args.hole_prompt_interface == 'sequential-holes-v1':
        code_paths.extend(Path(__file__).with_name(name) for name in
                          ('sequential_prompt.py', 'sequential_holes.py', 'mask_modes.py'))
    if args.strict_completion:
        code_paths.extend(Path(__file__).with_name(name) for name in
                          ('aot_masks.py', 'completion_certificate.py', 'sequential_run.py'))
    run_budgets = dict(BUDGETS, final=args.final_budget)
    if args.strict_completion:
        run_budgets['ours_final'] = None
    run = dict(model=args.model, revision=revision, **hashes, budgets=run_budgets,
               experiment_id=args.experiment_id, hole_prompt_interface=args.hole_prompt_interface,
               mask_mode=args.mask_mode, measure_mass=not args.no_mask_mass,
               strict_completion=args.strict_completion,
               model_load_seconds=load_seconds, service_initialization_seconds=time.monotonic()-service_start,
               hardware=dict(gpu=torch.cuda.get_device_name(), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                             visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'), cuda=torch.version.cuda),
               packages={name: importlib.metadata.version(name) for name in ('torch','transformers','xgrammar','llguidance','jsonschema')},
               binary_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                              [('compiler', COMPILER), ('runtime', RUNTIME), ('mask_server', RUNTIME.with_name('mask-server'))]},
               code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
               vocabulary_sha256=vocabulary_hash, planned_cells=cells, started_at=time.time(),
               sampling=dict(do_sample=True, temperature=.6, top_p=.95, top_k=20),
               continue_known_exclusion_error=args.continue_known_exclusion_error,
               scope=('Separate implementation/prompt-budget cohort with explicit original-attempt links; one attempt per new configuration.'
                      if args.experiment_id else
                      'Frozen original reasoning/prompt/sampling protocol, effective2020 schemas; new any-order and hybrid modes. Single primary attempts, not retries.'))
    run_path = args.output / 'runs' / slug / (str(time.time_ns()) + '.json')
    write_immutable(run_path, run)
    for cell in pending:
        if args.session_deadline is not None and time.time()+605 >= args.session_deadline:
            print('SESSION_RESERVE_REACHED; remaining cells unmeasured', flush=True)
            break
        if attempt_state(args.output, cell) != 'pending':
            continue
        marker = dict(cell, started_at=time.time(), run_metadata=str(run_path), budgets=run_budgets)
        write_immutable(args.output / 'started' / (cell['attempt_id'] + '.json'), marker)
        print('CASE_START', cell['attempt_id'], cell['task_id'], cell['system'], flush=True)
        with torch.inference_mode():
            row = run_attempt(model, tokenizer, cell, representations[cell['task_id']], session_module, service, vocabulary)
        row.update(run_metadata=str(run_path), vocabulary_sha256=vocabulary_hash,
                   code_sha256=run['code_sha256'], binary_sha256=run['binary_sha256'])
        write_immutable(args.output / 'attempts' / (cell['attempt_id'] + '.json'), row)
        print('CASE_DONE', cell['attempt_id'], row['status'], row.get('schema_valid'), row['timings']['T_request'], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        if row['status'] == 'runtime_failure':
            if (args.continue_known_exclusion_error and
                row.get('stop_reason') == str(dict(status='error', message='Excluded wire outside base domain'))):
                print('KNOWN_FAILURE_PRESERVED; continuing unattempted cells', flush=True)
                continue
            raise RuntimeError('Integration failure: preserved first attempt; stop and diagnose before further cells')


if __name__ == '__main__':
    main()
