"""Publish the isolated local-question run beside its previous-prompt control."""
import json
from experiments.analysis.best_prompt_review import OUT, compact, store, read
from pathlib import Path

NEW = Path('experiments/results/20261208T162824Z__prompt_comparison_tacc_full')
PREVIOUS = Path('experiments/results/20261207T035427Z__prompt_comparison_tacc_full')
OLD = Path('experiments/results/20261201T201857Z__prompt_comparison_tacc_full')
COHORT = 'localprompts_v3_60'

def build():
    rows = []
    for task in read('experiments/specs/targeted_semantic60/tasks.json')['tasks']:
        tid = task['id']
        cards = []
        for root, system, label in [(NEW, 'ours', 'Latest v3 prompts · ours'),
                                   (PREVIOUS, 'ours', 'Previous v1 prompts · ours'),
                                   (OLD, 'ours', 'Previous prompts · ours'),
                                   (OLD, 'xgrammar_ordered', 'XGrammar · saved previous run'),
                                   (OLD, 'unconstrained', 'Unconstrained · saved previous run')]:
            path = root/'raw/evaluations'/f'{tid}__{system}'/'result.json'
            if root == NEW:
                matches = list((root/'raw').glob(f'*/evaluations/{tid}__{system}/result.json'))
                if len(matches) != 1:
                    raise ValueError(f'Expected one latest result for {tid}: {matches}')
                path = matches[0]
            raw = read(path)
            card = compact(path, label)
            card.update(schema=task['schema'], original_input=task['input'], calls=[], sequence=[],
                        timing=raw.get('timing', {}), context_metadata=raw.get('generation', {}).get('context_metadata'))
            trace = raw.get('generation', {}).get('trace', [])
            for i, call in enumerate(raw.get('calls', [])):
                packet = {k:call[k] for k in ('input_text','text','output_ids','hole','lowering','phase',
                    'finish_reason','context_budget','conversation_messages','mask_metrics') if k in call}
                if i < len(trace):
                    packet['question'] = trace[i].get('question')
                card['calls'].append(packet)
                metrics = call.get('mask_metrics', {})
                card['sequence'].append(dict(call=i+1,path=call.get('hole',{}).get('target','whole document'),
                    kind=call.get('hole',{}).get('kind','document'),answer=call.get('text'),
                    input_tokens=len(call.get('input_ids',[])), answer_tokens=len(call.get('output_ids',[])),
                    blocked_argmax=metrics.get('argmax_blocked_steps'),removed_mass=metrics.get('removed_mass_sum')))
            cards.append(card)
        notes = ['Latest deterministic-local-v3 versus saved v1 and typed-seed controls. Qwen3-8B BF16, greedy, reasoning off, mask2; no retries.',
                 'Latest: 58 schema-valid completions, 2 compiler rejections; automatic semantics 34 pass, 15 fail, 9 review. Review flags are not confirmed failures.',
                 'Job 1203529 completed; 196 raw inventory files verified locally. Baselines are saved runs, not reruns; timing is descriptive across allocations.',
                 'This GPU run predates the new fieldwise unique-record runtime. Review decisions are specific to this cohort and exact output.']
        rows.append(store(OUT,COHORT,'Qwen/Qwen3-8B',tid,cards,task.get('reference'),notes))
    report = read(OUT/'report.json')
    cohort = dict(id=COHORT,title='Latest 60 · v3 prompts vs previous + baselines',
        description='Latest: 34 automatic semantic passes, 15 failures, 9 review, 2 rejections. Previous v1: 30 passes, 23 failures, 5 review, 2 rejections. Latest: 58 schema-valid completions.',
        evidence='Inspect exact source, schema, outputs, question sequences, conversation context, masks, and automatic findings. Latest verified run: job 1203529.',
        rows=rows,examples=['M-eval-364','M-eval-296','T03','B-kb_831_Normalized','M-eval-176'])
    report['cohorts'] = [cohort] + [c for c in report['cohorts'] if c['id'] != COHORT]
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False))
    print('Published', len(rows), 'local-prompt comparisons')

if __name__ == '__main__':
    build()
