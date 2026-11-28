"""Combine original FULL results with their explicitly matched timeout retries."""
import argparse
import copy
import json
import os
from pathlib import Path
from benchmarking.grammar_headroom.study_metrics import write_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--original', type=Path, required=True)
    ap.add_argument('--retry', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--include-eviction', action='store_true')
    args = ap.parse_args()
    original = json.loads((args.original / 'latest.json').read_text())
    retry = json.loads((args.retry / 'latest.json').read_text())
    key = lambda t: (t['model'], t['source_task_id'])
    replacements = {key(t): t for t in retry['tasks']}
    tasks = []
    provenance = []
    args.output.mkdir(parents=True, exist_ok=True)
    for task in original['tasks']:
        full = [r for r in task['runs'] if r['policy'] == 'full_kv']
        assert len(full) == 1
        source, label = args.original, 'original'
        selected = copy.deepcopy(task)
        selected['runs'] = copy.deepcopy(full)
        if key(task) in replacements:
            replacement = replacements.pop(key(task))
            assert full[0]['finish_reason'] == 'deadline'
            assert replacement['input'] == task['input']
            assert replacement['schema'] == task['schema']
            selected = copy.deepcopy(replacement)
            assert len(selected['runs']) == 1
            source, label = args.retry, 'retry'
        selected['decode_budgets'] = [0]
        run = selected['runs'][0]
        run['provenance'] = {'source_analysis': str(source.resolve()), 'attempt': label}
        run['diagnostic'] = f"[{label}] " + run.get('diagnostic', '')
        filename = label + '-' + run['trace_url']
        target = args.output / filename
        if not target.exists():
            os.link(source / run['trace_url'], target)
        run['trace_url'] = filename
        provenance.append({'model': task['model'], 'task': task['source_task_id'], **run['provenance']})
        if args.include_eviction:
            selected['decode_budgets'] = task['decode_budgets']
            for original_run in task['runs']:
                if original_run['policy'] == 'full_kv':
                    continue
                eviction = copy.deepcopy(original_run)
                eviction['provenance'] = {'source_analysis': str(args.original.resolve()), 'attempt': 'original'}
                filename = 'original-' + eviction['trace_url']
                target = args.output / filename
                if not target.exists():
                    os.link(args.original / eviction['trace_url'], target)
                eviction['trace_url'] = filename
                selected['runs'].append(eviction)
        tasks.append(selected)
    assert not replacements
    assert len(tasks) == 24 and sum(p['attempt'] == 'retry' for p in provenance) == 6
    study = {'capacity_mode': 'prompt_plus_budget', 'decode_budgets': [0],
             'phase': 'combined_full_context', 'completed_records': 24,
             'completed_unique_cases': 24, 'reused_unpressured_cases': 0,
             'selection': '18 original FULL attempts plus six longer timeout retries; original attempts preserved separately.',
             'provenance': provenance}
    if args.include_eviction:
        runs = [r for t in tasks for r in t['runs']]
        assert len(runs) == 120
        reused = sum(bool(r.get('reused_from')) for r in runs)
        study.update(decode_budgets=original['study']['decode_budgets'],
                     phase='combined_all_contexts', completed_records=len(runs),
                     completed_unique_cases=len(runs)-reused, reused_unpressured_cases=reused,
                     selection='Original 120-condition grid with six FULL timeout attempts replaced by longer retries. Eviction measurements and reused controls remain original. Time budgets differ; paired comparisons are descriptive.')
    (args.output / 'latest.json').write_text(json.dumps({'tasks': tasks, 'study': study}))
    write_metrics(tasks, args.output)
    print(f"Combined {study['completed_records']} results; six FULL retries")


if __name__ == '__main__':
    main()
