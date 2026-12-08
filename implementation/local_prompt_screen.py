"""Frozen, ours-only prompt diagnostic matrix; no adaptive per-task selection."""
from pathlib import Path
from implementation.headroom_replay import write_immutable
from implementation.prompt_template_bundle import load_template_bundle
from implementation.original60_deterministic_comparison import run

TASK_IDS = ('B-generate_calendar_event_ede388c2','M-eval-176','M-eval-086','M-eval-296',
            'T09','M-eval-219','M-eval-364','M-eval-267','B-kb_831_Normalized','M-eval-076',
            'M-eval-140','M-eval-088')
VARIANTS = ('scalar','presence','order','combined')

def screen(evaluator, tasks):
    by_id = {t['id']:t for t in tasks}
    chosen = [by_id[i] for i in TASK_IDS]
    args = evaluator.args
    original_output, original_systems = args.output, args.systems
    bundles = [(name,load_template_bundle(Path('experiments/specs/prompt_optimization_tacc')/
                                        f'deterministic_local_v2_{name}.json')) for name in VARIANTS]
    write_immutable(original_output/'screen.json',dict(tasks=TASK_IDS,variants={n:b.to_dict() for n,b in bundles},
        scheduled=len(TASK_IDS)*len(bundles),retries=0,adaptive_selection=False))
    try:
        args.systems = ['ours']
        for name,bundle in bundles:
            args.output = original_output/name
            print('STAGE local-prompt variant='+name,flush=True)
            run(evaluator,chosen,bundle)
    finally:
        args.output, args.systems = original_output, original_systems


def revision(evaluator, tasks):
    """One fixed v3 candidate: diagnostic12, then remaining48 if pilot passes."""
    import json
    args = evaluator.args
    original_output, original_systems = args.output, args.systems
    bundle = load_template_bundle(Path('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json'))
    by_id = {t['id']:t for t in tasks}
    pilot = [by_id[i] for i in TASK_IDS]
    rest = [t for t in tasks if t['id'] not in TASK_IDS]
    write_immutable(original_output/'revision.json',dict(pilot=TASK_IDS,remaining=[t['id'] for t in rest],
        template=bundle.to_dict(),template_sha256=bundle.sha256,retries=0,
        gate='12 valid completions and at least 6 automatic semantic passes'))
    try:
        args.systems = ['ours']
        args.output = original_output/'pilot'
        run(evaluator,pilot,bundle)
        rows = [json.loads((args.output/'evaluations'/f'{i}__ours'/'result.json').read_text()) for i in TASK_IDS]
        valid = sum(r.get('status')=='valid_completion' and r.get('schema_valid') is True for r in rows)
        semantic = sum(r.get('semantic_score',{}).get('passed') is True for r in rows)
        passed = valid == len(TASK_IDS) and semantic >= 6
        write_immutable(original_output/'pilot_gate.json',dict(passed=passed,valid=valid,semantic=semantic))
        print(f'STAGE revision pilot gate passed={passed} valid={valid} semantic={semantic}',flush=True)
        if passed:
            evaluator.seconds_remaining()
            args.output = original_output/'confirmation'
            run(evaluator,rest,bundle)
    finally:
        args.output, args.systems = original_output, original_systems
