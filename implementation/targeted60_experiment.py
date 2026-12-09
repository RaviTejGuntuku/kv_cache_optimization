"""Paired artifact study on the frozen semantic 60; one visible GPU per shard.

Three same-seed timing repetitions, fresh document KV, no generation retries.
Original records are immutable. Resumption skips completed and interrupted cells.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

from implementation import resident_experiment as resident
from implementation.headroom_replay import write_immutable, export_vocabulary
from implementation.run_semantic_tasks import parse_json, COMPILER, RUNTIME
from implementation.schema_validation import validator_for

SYSTEMS = ('ours', 'xgrammar_ordered', 'llguidance', 'unconstrained')
DEFAULT_TASKS = Path('experiments/specs/targeted_semantic60/tasks.json')
RUBRICS = Path('experiments/specs/targeted_semantic60/semantic_rubrics.json')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_once(path, value):
    """Configuration records must match on resume; result files never overwrite."""
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise RuntimeError('RESUME_CONFIGURATION_CHANGED: '+str(path))
    else:
        write_immutable(path, value)


def task_shards(tasks, count):
    """Spread each stratum by descending reference size, with deterministic ties."""
    shards = [[] for _ in range(count)]
    loads = [0] * count
    for stratum in sorted({t.get('stratum', '') for t in tasks}):
        group = [t for t in tasks if t.get('stratum', '') == stratum]
        for t in sorted(group, key=lambda t: (-len(json.dumps(t.get('reference'))), t['id'])):
            available = [i for i in range(count) if len(shards[i]) < (len(tasks)+count-1)//count]
            index = min(available, key=lambda i: (loads[i], len(shards[i]), i))
            shards[index].append(t)
            loads[index] += len(json.dumps(t.get('reference'))) + len(json.dumps(t['schema'])) // 4
    return shards


def cell_path(root, repetition, task, system, condition):
    return root/f'rep-{repetition}'/'evaluations'/f'{task}__{system}__{condition}.json'


def previous_stop(root, repetition, task, system):
    """Only explicit compiler rejection and observed whitespace loops suppress repeats."""
    for rep in range(repetition+1):
        for condition in ('cold', 'resident'):
            path = cell_path(root, rep, task, system, condition)
            if not path.exists():continue
            row = json.loads(path.read_text())
            if resident.clear_loop(row):return 'not_run_known_loop', str(path.relative_to(root))
            if row.get('status') == 'compiler_rejection':
                return 'not_run_known_rejection', str(path.relative_to(root))
    return None


def finish_row(task, row, prep, condition):
    """Derive output latency without independent validation or semantic scoring."""
    t = row.setdefault('timing', {})
    if row.get('status') == 'runtime_failure' and t.get('validation_seconds') is not None:
        row['original_status'] = row['status']
        row['status'] = 'validator_infrastructure_error'
    preparation = prep['preparation_seconds'] if condition == 'cold' else 0.
    t['schema_preparation_seconds'] = preparation
    if 'resident_request_seconds' in t:
        t['output_latency_seconds'] = t['resident_request_seconds'] + preparation
    if 'validated_request_seconds' in t:
        t['total_with_validation_seconds'] = t['validated_request_seconds'] + preparation
    row['preparation'] = prep if condition == 'cold' else dict(status='cache_hit', preparation_seconds=0.)
    row['legacy_semantic_score'] = row.pop('semantic_score', None)
    start = time.monotonic()
    if row.get('status') in ('valid_completion', 'schema_invalid') and row.get('output'):
        try:
            from implementation.targeted_semantic_scoring import score
            row['semantic_score'] = score(task, parse_json(row['output']))
        except Exception as error:
            row['semantic_score'] = dict(status='unscored', passed=None,
                reason='scorer_infrastructure_error', error=str(error), error_type=type(error).__name__)
    else:
        row['semantic_score'] = dict(status='unscored', passed=None, reason='no_evaluated_complete_document')
    t['semantic_scoring_seconds'] = time.monotonic()-start
    row['joint_valid'] = bool(row.get('schema_valid') is True and row['semantic_score'].get('passed') is True)
    return row


def prepare(task, system, baselines, vocabulary, tokenizer, vocab_size, completion_policy=None, *, max_hole_tokens=None, context_headroom_tokens=0, hole_token_limits=None):
    import xgrammar as xgr
    artifact = None
    memory = resident.MemoryProbe()
    start = time.monotonic()
    try:
        if system == 'ours':
            artifact = resident.PreparedSchema.prepare(task['schema'], vocabulary, tokenizer,
                vocab_size, mask_mode=2, measure_mass=True, completion_policy=completion_policy,
                max_hole_tokens=max_hole_tokens, context_headroom_tokens=context_headroom_tokens, hole_token_limits=hole_token_limits)
        elif system in {'xgrammar_ordered', 'xgrammar_any_order'}:
            baselines.compilers[system] = xgr.GrammarCompiler(baselines.info, max_threads=1, cache_enabled=True)
            artifact = baselines.prepare(system, task['schema'])
        elif system == 'llguidance':artifact = baselines.prepare(system, task['schema'])
        info = dict(status='prepared', preparation_seconds=time.monotonic()-start)
        if system == 'ours':info['completion_policy'] = dict(artifact.policy)
        if system == 'ours':info['detail'] = artifact.timings
    except Exception as error:
        info = dict(resident.preparation_failure(error), preparation_seconds=time.monotonic()-start)
    info['cpu_memory'] = memory.finish()
    return artifact, info


def run_pairs(args, tasks, baselines, vocabulary, tokenizer, config, model, backend, session_type):
    new_pairs = 0
    last_rep = min(args.repetitions, getattr(args, 'through_repetition', None)+1) if getattr(args, 'through_repetition', None) is not None else args.repetitions
    for rep in range(last_rep):
        for index, task in enumerate(tasks):
            shift = (index + rep) % len(SYSTEMS)
            for system in SYSTEMS[shift:] + SYSTEMS[:shift]:
                paths = {c:cell_path(args.output, rep, task['id'], system, c) for c in ('cold','resident')}
                if all(p.exists() for p in paths.values()):continue
                if args.max_new_pairs is not None and new_pairs >= args.max_new_pairs:return False
                new_pairs += 1
                name = task['id']+'__'+system
                prep_path = args.output/f'rep-{rep}'/'preparation'/f'{name}.json'
                artifact = None
                prep = None
                interrupted_pair = False
                # Never rerun a reserved generation after interruption. The other
                # condition may still run using a fresh preparation, reported below.
                for condition,path in paths.items():
                    started = args.output/f'rep-{rep}'/'started'/f'{name}__{condition}.json'
                    if started.exists() and not path.exists():
                        write_immutable(path, dict(id=task['id'], system=system, condition=condition,
                            repetition=rep, status='interrupted', generation_ran=None, seed=args.seed,
                            reasoning=False, retries=0, note='Reserved cell interrupted; no automatic retry'))
                        interrupted_pair = True
                if all(p.exists() for p in paths.values()):continue
                print(f'PAIR rep={rep} task={task["id"]} system={system}', flush=True)
                try:
                    for condition,path in paths.items():
                        if path.exists():continue
                        stop = previous_stop(args.output, rep, task['id'], system)
                        if stop:
                            row = dict(id=task['id'], system=system, status=stop[0], generation_ran=False,
                                       evidence_record=stop[1], timing={}, semantic_score={'status':'unscored','passed':None})
                        else:
                            if prep is None:
                                artifact, actual_prep = prepare(task, system, baselines, vocabulary, tokenizer, config.vocab_size, getattr(args, 'completion_policy', None))
                                if prep_path.exists():
                                    prep = json.loads(prep_path.read_text())
                                    write_immutable(args.output/f'rep-{rep}'/'resume-preparation'/f'{name}__{time.time_ns()}.json', actual_prep)
                                    if actual_prep['status'] != 'prepared':prep = actual_prep
                                else:
                                    prep = actual_prep
                                    write_immutable(prep_path, prep)
                                print(f'PREP rep={rep} task={task["id"]} system={system} status={actual_prep["status"]}', flush=True)
                            if prep['status'] != 'prepared':
                                row = dict(id=task['id'], system=system, status=prep['status'],
                                    preparation=prep, generation_ran=False, timing={}, semantic_score={'status':'unscored','passed':None})
                            else:
                                started = args.output/f'rep-{rep}'/'started'/f'{name}__{condition}.json'
                                write_immutable(started, dict(started_at=time.time(), resumed_pair=interrupted_pair))
                                cell = name+'__'+condition
                                row = resident.evaluate(task, system, artifact, baselines, model, tokenizer,
                                    backend, session_type, args.generation_seconds, args.seed,
                                    checkpoint=lambda snap,cell=cell:write_immutable(args.output/f'rep-{rep}'/'checkpoints'/cell/f'{time.time_ns()}.json',snap))
                                row = finish_row(task, row, prep, condition)
                        row.update(condition=condition, artifact_cache=condition, repetition=rep,
                                   seed=args.seed, reasoning=False, retries=0, shard_index=args.shard_index)
                        write_immutable(path, row)
                        print(f'CELL rep={rep} task={task["id"]} system={system} condition={condition} status={row["status"]} output_seconds={row.get("timing",{}).get("output_latency_seconds")} semantic={row.get("semantic_score",{}).get("status")}', flush=True)
                finally:
                    if system == 'ours' and artifact is not None:artifact.close()
                    if system == 'xgrammar_ordered':baselines.compilers[system] = None
    return last_rep == args.repetitions


def preflight(tasks):
    # Fail before billable inference, not halfway through the first patterned task.
    if not validator_for({'type':'string','pattern':'^[A-Z]+$'}).is_valid('ABC'):
        raise RuntimeError('REGEX_VALIDATOR_PREFLIGHT_FAILED')
    from implementation.targeted_semantic_scoring import score
    review = []
    for task in tasks:
        result = score(task, task['reference'])
        if result.get('passed') is not True:
            issues = result.get('issues', [])
            if result.get('status') != 'unscored' or not issues or any(i.get('disposition') != 'review' for i in issues):
                raise RuntimeError(f'SEMANTIC_PREFLIGHT_FAILED: {task["id"]}: {result}')
            review.append(task['id'])
    return dict(reference_checks=len(tasks), reference_manual_review=review)


def disk_checks(args, tasks, baselines, vocabulary, tokenizer, config):
    for task in tasks:
        for system in SYSTEMS:
            target = args.output/'disk-checks'/f'{task["id"]}__{system}.json'
            if target.exists():continue
            print('DISK '+task['id']+' '+system, flush=True)
            artifact, prep = prepare(task, system, baselines, vocabulary, tokenizer, config.vocab_size, getattr(args, 'completion_policy', None))
            try:
                if prep['status'] != 'prepared':row = dict(preparation=prep, status=prep['status'])
                else:
                    memory = resident.MemoryProbe()
                    try:
                        row = resident.disk_check(system, artifact,
                            args.output/'bundles'/f'{task["id"]}__{system}__{time.time_ns()}.json',
                            baselines, vocabulary, tokenizer, config.vocab_size)
                    finally:usage = memory.finish()
                    row.update(status='checked', save_load_check_cpu_memory=usage, preparation=prep)
                write_immutable(target, row)
            finally:
                if system == 'ours' and artifact is not None:artifact.close()
                if system == 'xgrammar_ordered':baselines.compilers[system] = None
    write_immutable(args.output/'DISK_FINISHED.json', {'finished_at':time.time()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tasks', type=Path, default=DEFAULT_TASKS)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=4)
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--generation-seconds', type=float, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--completion-policy', type=json.loads, default={'max_value_bytes':4096},
                   help='JSON execution policy for ours, persisted with artifacts; default gives unbounded strings 4096 wire bytes. Use max_value_bytes=256 to reproduce the prior cohort.')
    p.add_argument('--max-new-pairs', type=int)
    p.add_argument('--through-repetition', type=int, help='Optional staged barrier: execute through this repetition inclusive')
    p.add_argument('--disk-only', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--source-revision')
    args = p.parse_args()
    from implementation.completion_certificate import policy_values
    args.completion_policy = policy_values(args.completion_policy)
    if not (0 <= args.shard_index < args.shard_count) or args.repetitions < 1 or args.generation_seconds <= 0:
        p.error('Invalid shard, repetition count, or generation deadline')
    all_tasks = json.loads(args.tasks.read_text())['tasks']
    if len(all_tasks) != 60 or len({t['id'] for t in all_tasks}) != 60:p.error('Expected frozen 60 distinct task IDs')
    tasks = task_shards(all_tasks, args.shard_count)[args.shard_index]
    preflight_report = preflight(tasks)
    if args.preflight_only:
        print(json.dumps({'preflight':'passed','tasks':[t['id'] for t in tasks],**preflight_report}));return
    import torch
    from transformers import AutoTokenizer, AutoConfig, GenerationConfig, AutoModelForCausalLM
    from benchmarking.grammar_headroom import structured_generation_session as backend
    torch.set_num_threads(8)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(protocol='targeted60-paired-v2', model=resident.MODEL, revision=resident.REVISION,
        reasoning=False, systems=SYSTEMS, seed=args.seed, sampling=resident.SAMPLING,
        semantic_preflight=preflight_report, completion_policy=args.completion_policy,
        repetitions=args.repetitions, generation_seconds=args.generation_seconds,
        shard_index=args.shard_index, shard_count=args.shard_count, tasks=[t['id'] for t in tasks],
        task_manifest_sha256=digest(args.tasks), rubric_sha256=digest(RUBRICS),
        source_revision=args.source_revision or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes={str(path):digest(path) for path in (Path(__file__), Path(resident.__file__),
            Path('implementation/prepared_schema.py'), Path('implementation/sequential_holes.py'),
            Path('implementation/runtime_session.py'), Path('implementation/targeted_semantic_scoring.py'),
            COMPILER, RUNTIME, RUNTIME.with_name('mask-server'))},
        versions={name:importlib.metadata.version(name) for name in ('torch','transformers','xgrammar','llguidance')},
        xgrammar_threads=1, cross_document_kv=False, within_document_kv=True,
        primary_latency='setup plus generation; cold additionally preparation; independent validation excluded')
    # JSON normalization makes tuple/list representation stable on resume.
    save_once(args.output/'manifest.json', json.loads(json.dumps(manifest)))
    tokenizer = AutoTokenizer.from_pretrained(resident.MODEL, revision=resident.REVISION)
    config = AutoConfig.from_pretrained(resident.MODEL, revision=resident.REVISION)
    generation = GenerationConfig.from_pretrained(resident.MODEL, revision=resident.REVISION)
    eos = set(generation.eos_token_id if isinstance(generation.eos_token_id,list) else [generation.eos_token_id])
    baselines = resident.BaselineArtifacts(tokenizer, config.vocab_size, eos)
    startup = args.output/'startups'/str(time.time_ns())
    write_immutable(startup/'shared-setup.json', baselines.timings)
    vocabulary = args.output/'vocabulary.json'
    if not vocabulary.exists():export_vocabulary(baselines.info,tokenizer,eos,vocabulary)
    if args.disk_only:
        if not (args.output/'GPU_FINISHED.json').exists():raise RuntimeError('Run GPU comparisons before disk diagnostics')
        if not (args.output/'DISK_FINISHED.json').exists():disk_checks(args,tasks,baselines,vocabulary,tokenizer,config)
        return
    if (args.output/'GPU_FINISHED.json').exists():return
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one visible GPU required per shard')
    start = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(resident.MODEL,revision=resident.REVISION,dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    write_immutable(startup/'model-load.json',dict(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(0)))
    session_type = resident.timed_session_class(backend)
    warmup = session_type(model,tokenizer,resident.MODEL,generation_seconds=60,instrument=True)
    warmup.generate(tokenizer.encode('Hello',add_special_tokens=False),1,phase='final')
    warmup.cache=warmup.logits=None
    del warmup
    kernels={}
    for system in ('xgrammar_ordered','llguidance'):
        start=time.monotonic();template=baselines.prepare(system,{'type':'null'})
        engine=baselines.instantiate(system,template);engine.mask(torch.zeros(config.vocab_size,device=model.device))
        torch.cuda.synchronize();kernels[system]=time.monotonic()-start
        del engine,template
    write_immutable(startup/'kernel-warmup.json',kernels)
    if run_pairs(args,tasks,baselines,vocabulary,tokenizer,config,model,backend,session_type):
        write_immutable(args.output/'GPU_FINISHED.json',dict(finished_at=time.time()))


if __name__ == '__main__':main()
