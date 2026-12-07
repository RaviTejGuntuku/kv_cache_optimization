"""Publish the isolated local-question run beside its previous-prompt control."""
import json
from experiments.analysis.best_prompt_review import OUT, compact, store, read
from pathlib import Path

NEW = Path('experiments/results/20261207T035427Z__prompt_comparison_tacc_full')
OLD = Path('experiments/results/20261201T201857Z__prompt_comparison_tacc_full')
COHORT = 'localprompts60'

def build():
    rows = []
    for task in read('experiments/specs/targeted_semantic60/tasks.json')['tasks']:
        tid = task['id']
        cards = []
        for root, system, label in [(NEW, 'ours', 'New local prompts · ours'),
                                   (OLD, 'ours', 'Previous prompts · ours'),
                                   (OLD, 'xgrammar_ordered', 'XGrammar · saved previous run'),
                                   (OLD, 'unconstrained', 'Unconstrained · saved previous run')]:
            path = root/'raw/evaluations'/f'{tid}__{system}'/'result.json'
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
        notes = ['New deterministic-local-v1 versus the previous typed-seed prompts. Same original60 tasks, Qwen3-8B BF16, greedy, reasoning off, strict deterministic settings, mask2; no retries.',
                 'Both versions completed 58 schema-valid documents and rejected 2 schemas. Automatic semantic passes: new 30, previous 32. Review flags are not confirmed failures.',
                 'New job1198940 finished in22m26s; 193 raw inventory files verified locally. Controls are saved results from job1186305, not reruns. Separate allocations: timing is descriptive.',
                 'XGrammar and unconstrained outputs below are saved controls from the previous run, not new GPU evaluations. Reviews here are keyed to this version and exact raw output hash.']
        rows.append(store(OUT,COHORT,'Qwen/Qwen3-8B',tid,cards,task.get('reference'),notes))
    report = read(OUT/'report.json')
    cohort = dict(id=COHORT,title='Original 60 · NEW local prompts vs previous',
        description='New: 30 semantic passes, 23 failures, 5 review, 2 rejections. Previous: 32 passes, 18 failures, 8 review, 2 rejections. Both: 58 schema-valid completions.',
        evidence='Inspect exact source, schema, outputs, question sequences, conversation context, masks, and automatic findings. New run completed December 6 Central.',
        rows=rows,examples=['M-eval-364','M-eval-296','T03','B-kb_831_Normalized','M-eval-176'])
    report['cohorts'] = [cohort] + [c for c in report['cohorts'] if c['id'] != COHORT]
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False))
    print('Published', len(rows), 'local-prompt comparisons')

if __name__ == '__main__':
    build()
