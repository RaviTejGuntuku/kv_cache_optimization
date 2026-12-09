"""Frozen original60, one generation per system; no retries or prompt search."""
import re
import time

from implementation import resident_experiment as resident
from implementation import targeted60_experiment as shared
from implementation.completion_certificate import policy_values
from implementation.headroom_replay import write_immutable
from implementation.run_semantic_tasks import parse_json
from implementation.targeted_semantic_scoring import score

SYSTEMS = ('ours', 'xgrammar_ordered', 'xgrammar_any_order', 'unconstrained')
SUPPORTED_SYSTEMS = (*SYSTEMS, 'llguidance')
FORCED_BASELINES = frozenset(('xgrammar_ordered', 'xgrammar_any_order', 'llguidance'))


def schedule(tasks, systems=SYSTEMS):
    for index, task in enumerate(tasks):
        shift = index % len(systems)
        for system in systems[shift:] + systems[:shift]:
            yield task, system


def semantic_result(task, row, scorer=None):
    scorer = score if scorer is None else scorer
    if row.get('status') not in {'valid_completion', 'schema_invalid', 'invalid_json'}:
        return dict(passed=None, status='unscored', reason='no_complete_document'), None
    wire = row.get('output', '')
    match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', wire, re.DOTALL | re.IGNORECASE)
    framing = 'single_json_fence' if match else 'whole_response'
    try:
        return scorer(task, parse_json(match.group(1) if match else wire)), framing
    except (ValueError, TypeError) as error:
        return dict(passed=None, status='unscored', reason='uninterpretable_document', error=str(error)), framing


def run(evaluator, tasks, bundle):
    args = evaluator.args
    systems = tuple(getattr(args, 'systems', SYSTEMS))
    if not systems or len(set(systems)) != len(systems) or set(systems) - set(SUPPORTED_SYSTEMS):
        raise ValueError('INVALID_COMPARISON_SYSTEMS')
    scoring_policy = getattr(args, 'semantic_scoring', 'historical')
    scorer = score
    if scoring_policy == 'revised60-facts-v1':
        from implementation.revised60_semantic_scoring import score as scorer
    total = len(tasks) * len(systems)
    baselines = resident.BaselineArtifacts(evaluator.tokenizer, evaluator.model.config.vocab_size, evaluator.eos)
    write_immutable(args.output/'comparison.json', dict(
        systems=systems, tasks=[t['id'] for t in tasks], scheduled=total,
        repetitions=1, reasoning=False, decoding='greedy', strict_determinism=True,
        xgrammar_any_order={s: s == 'xgrammar_any_order' for s in systems if s.startswith('xgrammar_')}, xgrammar_jump_forward=True,
        forced_baselines=[s for s in systems if s in FORCED_BASELINES],
        template_sha256=bundle.sha256, semantic_scoring=scoring_policy,
        admission=__import__('implementation.preserved_context_admission',fromlist=['VERSION']).VERSION,
        hole_token_limits=getattr(args,'hole_token_limits',None),
        max_hole_tokens=getattr(args,'max_hole_tokens',None),
        context_headroom_tokens=getattr(args,'context_headroom_tokens',0)))
    for index, (task, system) in enumerate(schedule(tasks, systems), 1):
        evaluator.seconds_remaining()
        cell = args.output/'evaluations'/f'{task["id"]}__{system}'
        write_immutable(cell/'reservation.json', dict(task=task['id'], system=system, retries=0))
        print(f'STAGE comparison {index}/{total} {task["id"]} {system}', flush=True)
        artifact = None
        try:
            request_started_at = time.monotonic()
            artifact, prep = shared.prepare(task, system, baselines, evaluator.vocabulary,
                evaluator.tokenizer, evaluator.model.config.vocab_size,
                None if getattr(args,'max_hole_tokens',None) else policy_values({'max_value_bytes': 4096}),
                max_hole_tokens=getattr(args,'max_hole_tokens',None),
                context_headroom_tokens=getattr(args,'context_headroom_tokens',0),
                hole_token_limits=(getattr(args,'hole_token_limits',None) or {}).get(task['id']))
            write_immutable(cell/'preparation.json', prep)
            if prep['status'] != 'prepared':
                row = dict(prep, id=task['id'], system=system, generation_ran=False, retries=0)
            else:
                row = resident.evaluate(task, system, artifact, baselines, evaluator.model,
                    evaluator.tokenizer, evaluator.backend, evaluator.session_type,
                    evaluator.seconds_remaining(), args.seed,
                    interface='semantic_questions' if system == 'ours' else 'questions',
                    decoding='greedy', schema_context='omit' if system == 'ours' else 'include',
                    model_id=evaluator.model_id, model_revision=evaluator.revision,
                    weight_precision=args.weight_precision,
                    template_bundle=bundle if system == 'ours' else None,
                    baseline_forced_tokens=system in FORCED_BASELINES,
                    request_started_at=request_started_at,
                    checkpoint=lambda snap: write_immutable(cell/'checkpoints'/f'{time.time_ns()}.json', snap))
            from implementation.schemamason_telemetry import finish
            finish(row, evaluator.tokenizer)
            row['legacy_semantic_score'] = row.pop('semantic_score', None)
            started = time.monotonic()
            row['semantic_score'], row['semantic_extraction'] = semantic_result(task, row, scorer)
            timing = row.setdefault('timing', {})
            timing['semantic_scoring_seconds'] = time.monotonic()-started
            timing['schema_preparation_seconds'] = prep['preparation_seconds']
            if 'resident_request_seconds' in timing:
                timing['output_latency_seconds'] = timing['resident_request_seconds'] + prep['preparation_seconds']
            row['joint_valid'] = row.get('schema_valid') is True and row['semantic_score'].get('passed') is True
            write_immutable(cell/'result.json', row)
            evaluator.counter += 1
            print(f'RESULT {index}/{total} {task["id"]} {system} {row["status"]} semantic={row["semantic_score"].get("passed")}', flush=True)
        finally:
            if system == 'ours' and artifact is not None:
                artifact.close()
            if system in {'xgrammar_ordered', 'xgrammar_any_order'}:
                baselines.compilers[system] = None
